"""Per-run receipt writer and reader for pi_engine."""

from __future__ import annotations
import json
import logging
from collections.abc import Collection, Mapping
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from sys import float_info
from tempfile import TemporaryDirectory, gettempdir
from threading import Lock
from typing import Any, get_args
from easyicu.concept.export_metadata import AbsenceSemantics
from easyicu.research_agent.canonical_json import canonical_sha256, sha256_file
from pydantic import TypeAdapter

from easyicu.research_agent.authority.filesystem import AnchoredDirectory
from easyicu.research_agent.authority.filesystem import AuthorityFilesystemError
from easyicu.research_agent.concept_dict_audit import compute_concept_dict_fingerprint
from easyicu.runtime.platform_compat import secure_directory_tree
from .builder_context import PopulationContextRecord, population_context_from_build
from .builder_definitions import is_definition_record
from .contracts import ENDPOINT_LABELS, ToolContext
from .guard import _reject_constant, _unique_pairs
from .review_checkpoint import _INVALID
from .workspace import atomic_write, public_file
from .writer_guidance import merge_writer_ack

RECEIPT_FILE = "receipts/run_receipt.json"
_PAUSE_FILE = "paused_receipts.json"
_PATH_FILE = "paused_paths.json"
_PATH_FIELDS = ("literature_packet", "skills_dir")
_FINDING_FIELDS = tuple("severity code message fix_hint location finding_class".split())
_ABSENCE_TYPES = get_args(AbsenceSemantics)
_BUILDER_IDENTITY_FIELDS = (
    "analysis_unit",
    "n_rows",
    "patient_identity_available",
    "n_patients",
)


def project_usage(value: object, model: object) -> dict[str, Any]:
    model = model.get("id") if isinstance(model, dict) else model
    model = model if isinstance(model, str) and model else None
    fields = dict(schema_version="easyicu.pi-run-usage/1", model=model)
    value = value if isinstance(value, dict) and model else {}
    if any(value.get(key) != bound for key, bound in fields.items()):
        value = {}
    keys = "input_tokens output_tokens cached_input_tokens".split()
    counts = {key: value.get(key) for key in keys}
    valid = all(type(n) is int and 0 <= n < 2**53 for n in counts.values())
    if not valid or counts["cached_input_tokens"] > counts["input_tokens"]:
        counts, value = dict.fromkeys(counts, 0), {}
    cost = value.get("estimated_cost_usd")
    reason = value.get("cost_reason_code", "usage_unavailable")
    priced = reason is None and type(cost) in (int, float)
    if not priced or not 0 <= cost <= float_info.max:
        cost = None
        reason = reason if reason == "price_unavailable" else "usage_unavailable"
    return dict(fields, **counts, estimated_cost_usd=cost, cost_reason_code=reason)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_receipt(run: Path) -> dict[str, Any] | None:
    from .replication_artifacts import read_replication_progress

    path = public_file(run, RECEIPT_FILE)
    if path is None:
        return None
    receipt = json.loads(path.read_bytes())
    if not isinstance(receipt, dict):
        return receipt
    receipt.pop("database_progress", None)
    if states := read_replication_progress(run):
        terminal = receipt.get("status") in ("done", "failed", "cancelled", "refused")
        receipt["database_progress"] = {
            db: "failed" if terminal and state in {"queued", "running"} else state
            for db, state in states.items()
        }
    return receipt


def _checkpoint_json(root, path):
    from .tools_results import _open_artifact

    with _open_artifact(root, path) as handle:
        return json.load(handle, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def _pause_digests(run, receipt, paths):
    journal = None
    with suppress(FileNotFoundError):
        journal = canonical_sha256(_checkpoint_json(run.workspace, _ANALYSIS_FILE))
    extra = [canonical_sha256(paths)] if paths else []
    return [run.run_id, run.session_id, canonical_sha256(receipt), journal, *extra]


def private_flow(private_dir: Path, name: str) -> dict[str, Any]:
    """Read exact aggregate counts from the reviewer-only side of a run."""
    with AnchoredDirectory.open(private_dir) as directory:
        with directory.open_regular(f"cohort_flow_{name}.json") as handle:
            flow = json.load(handle)
    if isinstance(flow, dict):
        # Population audits read the artifact-bound record directly.
        flow.pop("population_context_generation", None)
        flow.pop("population_context_audit", None)
        flow.pop("registered_exact_zero_counts", None)
    return flow


def write_cohort_flow(
    workspace: Path,
    name: str,
    public: list[dict],
    exact: dict,
    *,
    private_dir: Path | None = None,
) -> str:
    filename = f"cohort_flow_{name}.json"
    public_json = (json.dumps(public, indent=2) + "\n").encode()
    with (
        secure_directory_tree(workspace, ("results",), create=True) as results,
        AnchoredDirectory.open(results.path) as public_dir,
    ):
        results.assert_still_selected()
        if private_dir is not None:
            exact_json = (json.dumps(exact, indent=2) + "\n").encode()
            with AnchoredDirectory.open(private_dir) as directory:
                directory.replace_bytes(filename, exact_json)
        public_dir.replace_bytes(filename, public_json)
    return f"results/{filename}"


def _record_concept_definitions(receipt: dict[str, Any], definitions: Any) -> None:
    concepts = {
        row["key"]: definition_id
        for row in (definitions if isinstance(definitions, list) else ())
        if is_definition_record(row)
        and row["key"] != "population"
        and isinstance(definition_id := row.get("definition_id"), str)
        and definition_id
    }
    if concepts:
        receipt["concept_definitions"] = dict(
            sorted({**receipt.get("concept_definitions", {}), **concepts}.items())
        )


class RunReceipt:
    def __init__(
        self,
        run: ToolContext,
        model: Mapping[str, str],
        allowed_tools: Collection[str],
        validator_tools: Collection[str] = (),
        *,
        reopen: bool = False,
    ) -> None:
        self.run, self.allowed_tools, self._validators = (
            run,
            frozenset(allowed_tools),
            frozenset(validator_tools),
        )
        self._path, self._lock, self._last_tool_failed = (
            run.workspace / RECEIPT_FILE,
            Lock(),
            False,
        )
        self._tools: list[dict[str, Any]] = []
        self._deliverables: dict[str, dict[str, Any]] = {}
        self._findings: dict[str, list[dict[str, str]]] = {}
        self._receipt: dict[str, Any] = {
            "run_id": run.run_id,
            "job_id": run.run_id,
            "engine_config": run.config.model_dump(mode="json"),
            "model": {k: model[k] for k in ("provider", "id") if model.get(k)},
            "started": _utc_now(),
            "ended": None,
            "status": "running",
            "tools_called": self._tools,
        }
        if run.review_mode == "interactive":
            self._receipt["review_session"] = run.session_id
        if reopen:
            saved = self.read_paused()
            self._receipt.update(saved)
            self._tools = saved["tools_called"]
            self._deliverables = {item["path"]: item for item in saved["deliverables"]}
            self._findings["prior"] = saved["validator_findings"]
        else:
            self._write()

    def read_paused(self) -> dict[str, Any]:
        from .state_upgrade import inspect

        if code := inspect(self.run.workspace).get("error_code"):
            raise ValueError(code)
        with suppress(*_INVALID):
            expected = _checkpoint_json(self.run.private_dir, _PAUSE_FILE)
            saved = _checkpoint_json(self.run.workspace, RECEIPT_FILE)
            paths = {}
            with suppress(FileNotFoundError):
                paths = _checkpoint_json(self.run.private_dir, _PATH_FILE)
                if not paths or paths.keys() - _PATH_FIELDS:
                    raise ValueError
            actual = _pause_digests(self.run, saved, paths)
            if saved["status"] == "paused" and actual == expected:
                restored = {name: Path(value) for name, value in paths.items()}
                self.run = replace(self.run, **(dict.fromkeys(_PATH_FIELDS) | restored))
                return saved
        raise ValueError("Paused PI receipts failed integrity verification.")

    def _write(self, **updates) -> None:
        try:
            saved = read_receipt(self.run.workspace)
        except (OSError, ValueError):
            saved = None
        body = self._receipt | updates
        if isinstance(saved, dict) and isinstance(saved.get("confirmations"), list):
            body["confirmations"] = saved["confirmations"]
        body["deliverables"] = list(self._deliverables.values())
        body["validator_findings"] = [
            item for rows in self._findings.values() for item in rows
        ]
        from .review_checkpoint import _recorded_entry

        if not _recorded_entry("run", body, self.run.config.min_cell, self.allowed_tools):
            raise ValueError("Invalid native run receipt.")
        if skills := body.get("publication_skills"):
            merge_writer_ack(self._path, skills)
        was_paused = self._receipt["status"] == "paused"
        if updates and "paused" in (updates["status"], self._receipt["status"]):
            with AnchoredDirectory.open(self.run.private_dir) as directory:
                if updates["status"] == "paused":
                    paths = {}
                    for name in _PATH_FIELDS:
                        if (path := getattr(self.run, name)) is not None:
                            paths[name] = str(path)
                    if paths:
                        directory.replace_bytes(_PATH_FILE, json.dumps(paths).encode())
                    digests = _pause_digests(self.run, body, paths)
                    directory.replace_bytes(_PAUSE_FILE, json.dumps(digests).encode())
                else:
                    directory.unlink(_PAUSE_FILE, missing_ok=True)
        atomic_write(self._path, json.dumps(body, indent=2) + "\n")
        self._receipt = body
        if was_paused and body["status"] != "paused":
            try:
                with AnchoredDirectory.open(self.run.private_dir) as directory:
                    directory.unlink(_PATH_FILE, missing_ok=True)
            except (AuthorityFilesystemError, OSError) as exc:
                logging.getLogger(__name__).warning(
                    "pi_paused_paths_cleanup_failed (%s)", type(exc).__name__
                )

    def record_tool(self, name: str, result: Mapping[str, Any]) -> None:
        data = result.get("data")
        if name == "pe_spec_freeze" and result.get("status") == "ok" and isinstance(data, dict) and (digest := data.get("sha256")):
            run = self.run
            sources = sorted((k, v) for k, v in run.source.items() if k != "path")
            plan = [run.run_id, sources, digest]
            data["plan_digest"] = canonical_sha256(plan)
        with self._lock:
            if self._receipt["status"] == "paused":
                return
            guard = (
                result.get("guard")
                if result.get("guard") in ("passed", "redacted", "blocked")
                else "blocked"
            )
            self._last_tool_failed = guard == "blocked" or result.get("status") != "ok"
            call = {
                "tool": name if name in self.allowed_tools else "unknown_tool",
                "ts": _utc_now(),
                "guard_status": guard,
            }
            self._tools.append(call)
            from .readiness import READINESS_FILE

            if not self._last_tool_failed or READINESS_FILE in result.get("files", []):
                if not self._last_tool_failed and call["tool"] == "pe_data_build_table":
                    data = result.get("data", {})
                    for key in _BUILDER_IDENTITY_FIELDS:
                        if key in data:
                            call[key] = data[key]
                    semantics = data.get("absence_semantics")
                    if isinstance(semantics, dict):
                        call["absence_semantics"] = {
                            key: kind
                            for key, kind in semantics.items()
                            if isinstance(key, str) and kind in _ABSENCE_TYPES
                        }
                    if isinstance(data.get("definitions"), list) and all(
                        map(is_definition_record, data["definitions"])
                    ):
                        call.update(
                            definitions=data["definitions"], path=data.get("path")
                        )
                        if population := data.get("population_context"):
                            call["population_context"] = population
                        _record_concept_definitions(self._receipt, data["definitions"])
                for rel in result.get("files", []):
                    if self._last_tool_failed and rel != READINESS_FILE:
                        continue
                    path = public_file(self.run.workspace, rel)
                    if path and rel != RECEIPT_FILE:
                        self._deliverables[rel] = {
                            "path": rel,
                            "sha256": sha256_file(path),
                            "bytes": path.stat().st_size,
                        }
            if guard != "blocked" and name in self._validators:
                data = result.get("data")
                findings = (
                    data.get("findings")
                    if isinstance(data, Mapping) and "advisory_review" not in data
                    else None
                )
                if isinstance(findings, list):
                    self._findings[name] = [
                        {
                            k: item[k]
                            for k in _FINDING_FIELDS
                            if isinstance(item.get(k), str)
                        }
                        for item in findings
                        if isinstance(item, dict)
                    ]
            self._write()

    def finish(self, status: str, *, model_usage: object = ...) -> None:
        with self._lock:
            usage = {}
            if model_usage is not ...:
                model = self._receipt["model"]
                usage["model_usage"] = project_usage(model_usage, model)
            if self._receipt["status"] == "cancelled":
                if usage and "model_usage" not in self._receipt:
                    self._write(status="cancelled", **usage)
                return
            self._write(
                ended=None if status in {"paused", "running"} else _utc_now(),
                status="failed"
                if status == "done" and self._last_tool_failed
                else status,
                **usage,
            )


# This journal contains typed native-call arguments and guarded estimates. Keep it
# separate from the run lifecycle receipt, which also has a headless writer.
_ANALYSIS_FILE = "receipts/analysis_calls.json"
_ANALYSIS_LOCK = Lock()


def read_analysis(ctx: ToolContext, *, strict=False) -> dict[str, Any]:
    path = public_file(ctx.workspace, _ANALYSIS_FILE)
    if path:
        hook = _unique_pairs if strict else None
        return json.loads(path.read_bytes(), object_pairs_hook=hook)
    return {"tables": {}, "analyses": []}


def update_failed_builds(ctx: ToolContext, add=None, drop=None) -> None:
    with _ANALYSIS_LOCK:
        j = read_analysis(ctx)
        fb = [x for x in j.get("failed_builds", []) if not (drop and drop(x))]
        fb.extend([add] if add is not None else ())
        j.update(failed_builds=fb) if fb else j.pop("failed_builds", None)
        raw = json.dumps(j, allow_nan=False) + "\n"
        atomic_write(ctx.workspace / _ANALYSIS_FILE, raw)


def read_builder_definitions(ctx: ToolContext) -> list[dict]:
    journal = read_analysis(ctx)
    if "builder_definitions" in journal:
        return journal["builder_definitions"] or []
    return [
        call
        for call in (read_receipt(ctx.workspace) or {}).get("tools_called", [])
        if isinstance(call, dict)
        and call.get("tool") == "pe_data_build_table"
        and "definitions" in call
    ]


def read_population_context(ctx: ToolContext, table_path: str) -> PopulationContextRecord | None:
    for build in reversed(read_builder_definitions(ctx)):
        if isinstance(build, dict) and build.get("path") == table_path:
            try:
                info = (ctx.workspace / table_path).lstat()
            except OSError:
                return None
            context = population_context_from_build(build)
            stamp = f"{info.st_ino:x}-{info.st_mtime_ns:x}"
            if context and context.get("generation", "").partition("/")[2] == stamp:
                return context
    return None


def endpoint_labels(arguments: Mapping[str, Any]) -> dict[str, str]:
    from .discovery_safeguards import ProtocolText

    text = TypeAdapter(ProtocolText)
    return {
        key: text.validate_python(arguments[key], strict=True)
        for key in ENDPOINT_LABELS
        if arguments.get(key) is not None
    }


def record_analysis(
    ctx: ToolContext, name: str, arguments: Mapping[str, Any], result: Mapping[str, Any]
) -> None:
    if result.get("status") != "ok" or result.get("guard") not in {
        "passed",
        "redacted",
    }:
        return
    is_table = name == "pe_data_build_table"
    is_sandbox = name == "pe_sandbox_run_python"
    estimates = (
        result.get("data", {}).get("estimates", [])
        if name.startswith("pe_methods_")
        else []
    )
    figures = [path for path in result.get("files", []) if path.startswith("figures/")]
    figure_fields = {"files": figures} if figures else {}
    discovery = result.get("data", {}).get("discovery", {})
    if figures and discovery.get("status") == "frozen":
        figure_fields["figure_spec_hash"] = arguments.get("spec_hash")
    selector = arguments["method"] if name == "pe_methods_ext" else None
    is_ext = selector is not None
    if is_ext and (selector == "list" or selector.startswith("describe:")):
        return
    is_describe = name == "pe_methods_describe"
    advisory_method = not estimates and name in {
        "pe_methods_competing_risks",
        "pe_methods_missing_data",
        "pe_methods_ipw_missing",
        "pe_methods_multiple_testing",
    }
    if not figures and not (
        is_table
        or is_sandbox
        or estimates
        or is_describe
        or is_ext
        or advisory_method
        or name
        in {"pe_methods_prediction_validation", "pe_methods_external_validation"}
    ):
        return
    from .methods_ext import _survival_table_binding as survival
    from .registry import all_tools

    labels = endpoint_labels(arguments) if name.startswith("pe_methods_") else {}
    binds_survival = selector in survival.SURVIVAL_BUILD_KEY_METHODS

    with _ANALYSIS_LOCK:
        journal = read_analysis(ctx, strict=binds_survival)
        if advisory_method:
            journal["advisory_methods"] = sorted({*journal.get("advisory_methods", ()), name})
            if labels:
                bindings = journal.setdefault("advisory_bindings", [])
                bindings.append(dict(tool=name, **labels))
        elif is_sandbox:
            # The sandbox result lists its submitted script before generated artifacts.
            script = (result.get("files") or [None])[0]
            journal["analyses"].append(
                {"tool": name, "sandbox_script": script, **figure_fields}
            )
        else:
            spec = next(tool for tool in all_tools(ctx.config) if tool.name == name)
            protocol = {}
            if spec.group == "methods" and "safeguards" not in ctx.config.disabled_tool_groups:
                protocol = {key: arguments.get(key) for key in ("idea_id", "spec_hash")}
                arguments = {key: value for key, value in arguments.items() if key not in {"idea_id", "spec_hash"}}
            arguments = {
                key: value
                for key, value in arguments.items()
                if key not in ENDPOINT_LABELS
            }
            typed = spec.params.model_validate(arguments).model_dump(
                mode="json", exclude_unset=is_table or name in {'pe_methods_psm', 'pe_methods_iptw'}
            )
            model = typed.get("model", {})
            if is_describe and model.get("strategy") == "table_one":
                model.pop("strategy")
                model.pop("ci_method")
            if is_describe and not typed["model"]["p_values_required"]:
                typed["model"].pop("p_values_required")
                for variable in typed["model"]["variables"]:
                    variable.pop("test")
            if is_table:
                path = f"tables/{typed['name']}.parquet"
                if path not in result["files"]:
                    raise ValueError("Missing native table artifact")
                journal["tables"][path] = typed
                if typed.get("include_patient_key"):
                    stamps = journal.setdefault("grouped_ctime", {})
                    stamps[path] = (ctx.workspace / path).lstat().st_ctime_ns
                data = result.get("data", {})
                if definitions := data.get("definitions"):
                    _record_concept_definitions(journal, definitions)
                    if "population_context" in data and not any(
                        isinstance(row.get("window"), dict)
                        and row["window"].get("concept_key")
                        for row in definitions
                    ):
                        definitions = [
                            row.copy()
                            for row in definitions
                            if row["key"] != "population"
                        ]
                        for row in definitions[1:]:
                            row.pop("population_rules", None)
                    try:
                        fingerprint = {
                            "concept_dict_fingerprint": compute_concept_dict_fingerprint().to_dict()
                        }
                    except (OSError, ValueError):
                        fingerprint = {}
                    journal.setdefault("builder_definitions", []).append(
                        {
                            "path": path,
                            "source_binding": ctx.source.get("registry_entry_sha256"),
                            "definitions": definitions,
                            "columns": data.get("columns", {}),
                            "cohort_flow": data.get("cohort_flow", {}),
                            **{
                                key: data[key]
                                for key in _BUILDER_IDENTITY_FIELDS
                                if key in data
                            },
                            **{k: data[k] for k in ("population_context",) if k in data},
                            **fingerprint,
                            **{
                                key: data[key]
                                for key in (
                                    "observation_semantics_audit",
                                    "registered_exact_zero_counts",
                                )
                                if key in data
                            },
                        }
                    )
                else:  # Pin later fits to this build, which carries no definitions.
                    journal.setdefault("builder_definitions", []).append(
                        {"path": path, "definitions": []}
                    )
            else:
                path = typed["params"].get("table_path") if is_ext else typed["table_path"]
                if is_ext:
                    if binds_survival:
                        path = survival.resolve_build_table(ctx, path, journal=journal)
                        if not path:
                            raise ValueError("Missing canonical survival table")
                    if isinstance(path, str):
                        path = typed["params"]["table_path"] = Path(path).as_posix()
                if selector == "landmark_categorical_association":
                    policy = result["data"]["repeated_stay_policy"]
                    typed["params"]["repeated_stay_policy"] = policy
                table = journal["tables"].get(path) if isinstance(path, str) else None
                if name == "pe_methods_prediction_validation" and (axes := typed["model"]["subgroups"]):
                    subgroups = [{"column": axis["column"]} for axis in axes]
                    typed["model"]["subgroups"] = subgroups
                    model = arguments["model"]
                    if not isinstance(model, Mapping):
                        model = typed["model"]
                    arguments["model"] = dict(model, subgroups=subgroups)
                journal["analyses"].append(
                    {
                        "tool": name,
                        "arguments": arguments,
                        "effective_arguments": typed,
                        **figure_fields,
                        "database": ctx.source.get("database"),
                        "source_binding": ctx.source.get("registry_entry_sha256"),
                        "table": table,
                        "builder_definition_count": len(journal.get("builder_definitions", ())),
                        **protocol,
                        "recorded_at": _utc_now(),
                        **(labels),
                        **(
                            {
                                "tables": [
                                    table
                                    for table in result["data"]["tables"]
                                    if table["id"] == "table_one"
                                ]
                            }
                            if is_describe
                            else {}
                        ),
                        **{
                            key: result["data"][key]
                            for key in ("matching", "weighting", "balance_summary")
                            + ("assessable_subset", "ci_method")
                            if key in result["data"]
                        },
                        **({"tte_methods": result["data"]["tte_methods"]} if "tte_methods" in result.get("data", {}) else {}),
                        "estimates": [dict(item, **labels) for item in estimates],
                    }
                )
        atomic_write(
            ctx.workspace / _ANALYSIS_FILE, json.dumps(journal, allow_nan=False) + "\n"
        )


# Bind each method receipt to the build that supplied its table even when a client
# submits multiple tools in parallel. Target replays dispatch directly.
_DISPATCH_LOCKS = tuple(Lock() for _ in range(64))


def dispatch_recorded(
    name: str, arguments: Mapping[str, Any], ctx: ToolContext
) -> dict[str, Any]:
    from .review_checkpoint import _result, transact
    from .state_upgrade import inspect

    if code := inspect(ctx.workspace).get("error_code"):
        return dict(_result(code).model_dump(), guard="blocked")

    # Exported scripts hold this context for the lifetime of their replay.
    if ctx.private_dir is None and ctx.session_id == ctx.run_id == "replay":
        authority = vars(ctx).get("_replay_authority")
        if authority is None and name == "pe_spec_freeze":
            for candidate in (Path(gettempdir()), Path.home(), Path("/var/tmp")):
                scratch = candidate.resolve()
                if not scratch.is_relative_to(ctx.workspace.resolve()):
                    with suppress(OSError):
                        authority = TemporaryDirectory(prefix="easyicu-plan-lock-", dir=scratch)
                        vars(ctx)["_replay_authority"] = authority
                        break
        if authority is not None:
            ctx = replace(ctx, private_dir=Path(authority.name))
    return transact(ctx, name, arguments)


def dispatch_unpaused(
    name: str, arguments: Mapping[str, Any], ctx: ToolContext
) -> dict[str, Any]:
    from .readiness import record_readiness

    return record_readiness(name, ctx, lambda: _dispatch_recorded(name, arguments, ctx))


def _dispatch_recorded(
    name: str, arguments: Mapping[str, Any], ctx: ToolContext
) -> dict[str, Any]:
    from . import plan_revision
    from .registry import dispatch

    if name == "pe_export_package":
        from .reproducible_project import finish_export
        with _DISPATCH_LOCKS[hash(ctx.workspace) % len(_DISPATCH_LOCKS)]:
            result = dispatch(name, arguments, ctx)
            if result.get("error_code") == "plan_lock_mismatch":
                return result
            return finish_export(ctx, arguments, result)
    if not (
        name in {"pe_data_build_table", "pe_sandbox_run_python", "pe_literature_search"}
        or name == "pe_results_write_manuscript"
        or name.startswith("pe_methods_")
    ):
        return dispatch(name, arguments, ctx)
    with _DISPATCH_LOCKS[hash(ctx.workspace) % len(_DISPATCH_LOCKS)]:
        result = dispatch(name, arguments, ctx)
        try:
            record_analysis(ctx, name, arguments, result)
        except (OSError, ValueError, KeyError, StopIteration):
            return {
                "status": "error",
                "error_code": "pe_analysis_receipt_failed",
                "summary": "The guarded analysis receipt could not be recorded.",
                "data": {},
                "files": [],
                "guard": "blocked",
            }
        return plan_revision.record(ctx, name, arguments, result)
