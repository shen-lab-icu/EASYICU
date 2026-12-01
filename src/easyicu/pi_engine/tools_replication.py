"""Replay native analysis receipts against the existing authorized source bindings."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from easyicu.databases.profiles import get_database_profile
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.methods.sensitivity import compute_meta_analysis
from easyicu.webserver import demo_source_storage as storage

from .contracts import FlowStep, ToolContext, ToolResult, ToolSpec
from .discovery_safeguards import latest_protocol
from .guard import guard_output
from .receipts import read_analysis, read_builder_definitions
from .replication_absence import absence_issue, effective
from .replication_artifacts import (
    DatabaseState,
    ReplicationReport,
    _Concordance,
    _DatabaseResult,
    _DIRECTORY,
    _Effect,
    _Pooled,
    _RATIOS,
    write_replication_progress,
)
from .workspace import atomic_write

_CRITICAL = NormalDist().inv_cdf(.975)
_Database = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_. -]{0,39}$")]
_FIELDS = "units absence_semantics rule_elements missing_components window".split()
_COUNTS = {"absence_assessment", "criterion_combinations", "availability"}
_ALIAS = {"absence_semantics": "absence", "rule_elements": "declare"}


def definition_digests(data: dict | None, *, cross_db: bool = False) -> dict:
    defs = data.get("definitions") if isinstance(data, dict) else None
    top = (data.get("absence_semantics") or {}) if not cross_db and defs else {}
    out, skip = {}, _COUNTS if cross_db else ()
    for r in defs if isinstance(defs, list) else ():
        if isinstance(r, dict) and isinstance(k := r.get("key"), str):
            raw = r.get("absence_semantics"), r.get("absence")
            abs_v = (*(effective(*raw) if cross_db else raw), top.get(k))
            if abs_v[0] != raw[0]:
                r = r | {"absence_semantics": abs_v[0]}
                # The producer can also record the raw label in its missingness rule.
                rules = r.get("rule_elements")
                slot = rules.get("missingness") if isinstance(rules, dict) else None
                if isinstance(slot, dict) and slot.get("origin") == "producer":
                    if slot.get("value") == raw[0]:
                        r["rule_elements"] = rules | {
                            "missingness": slot | {"value": abs_v[0]}
                        }
            v = {f: r.get(f) for f in _FIELDS} | {"absence_semantics": abs_v}
            v["definitions"] = {x: y for x, y in r.items() if x not in skip}
            out[k] = {f: canonical_sha256(y) for f, y in v.items()}
    return out


def diff_definitions(left: dict, data: dict | None, *, cross_db: bool = False) -> dict:
    right = definition_digests(data, cross_db=cross_db)
    return {
        k: bad or ["definitions_mismatch"]
        for k in sorted(left | right)
        for a, b in [(left.get(k, {}), right.get(k, {}))]
        for bad in [[f"{f}_mismatch" for f in _FIELDS if a.get(f) != b.get(f)]]
        if bad or a.get("definitions") != b.get("definitions")
    }


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    estimate_ref: str | None = Field(default=None, max_length=100,
                                    description="The estimate key returned by a native method. Defaults to the latest supported fit.")
    databases: list[_Database] | None = Field(default=None, max_length=30)


def _effect(item: dict) -> _Effect | None:
    if item.get("supported") is not True:
        return None
    try:
        return _Effect.model_validate({key: item.get(key) for key in _Effect.model_fields})
    except ValueError:
        return None


def _primary(ctx: ToolContext, reference: str | None) -> tuple[dict, dict, _Effect] | str:
    for call in reversed(read_analysis(ctx)["analyses"]):
        if call["tool"] == "pe_sandbox_run_python" and reference is None:
            return "sandbox_primary"
        if call.get("database") != ctx.source.get("database"):
            continue
        for item in call["estimates"]:
            if reference is not None and item.get("id") != reference:
                continue
            effect = _effect(item)
            if effect is not None:
                return (call, item, effect) if call.get("table") else "unregistered_table"
            if reference is not None:
                return "unsupported_estimate"
        if reference is None and any(item.get("supported") is True for item in call["estimates"]):
            return "unsupported_estimate"
    return "estimate_receipt_missing"


def _database(value: str) -> str:
    try:
        return get_database_profile(value).key
    except (KeyError, ValueError):
        return value.strip().casefold()


def bind_demo_source(database: str, *, archive_sha256: str | None = None) -> dict[str, str] | None:
    """Bind a source by the staged release digest or the registered database key."""
    for spec in storage.SOURCES:
        matched = spec.database == database if archive_sha256 is None else spec.archive_sha256 == archive_sha256
        if not matched:
            continue
        try:
            raw = storage.source_paths(spec).raw
            if storage.verified_public_demo_raw(raw) == spec:
                return {"database": database, "path": str(raw), "format": "parquet", "binding": "public_demo", **{k: v for k, v in (("release", getattr(spec, "version", None)), ("source_id", getattr(spec, "id", None))) if v}}
        except (OSError, ValueError):
            continue
    return None


def _coverage(ctx: ToolContext, keys: list[str]) -> dict[str, Literal["absent", "missing_is_unknown"]]:
    from . import tools_data

    profile = tools_data._profile(ctx)
    gaps = {}
    with tools_data.availability_source_snapshot(profile.schema_database):
        for key in keys:
            concept = profile.concept(key)
            if (tools_data.structural_outcome_unavailability(key, profile.schema_database)
                    or (not concept.mapped and concept.derivation_status != "degraded")):
                gaps[key] = "absent"
            elif concept.derivation_status == "degraded" or concept.derivation_reason_code == "missing_is_unknown":
                gaps[key] = "missing_is_unknown"
    return gaps


def _cohort_flow(build: dict, ctx: ToolContext) -> list[FlowStep]:
    flow = build.get("cohort_flow")
    if not isinstance(flow, dict):
        return []
    minimum = ctx.config.min_cell

    def count(value):
        if type(value) is int:
            return value if value >= minimum else f"<{minimum}"
        return f"<{minimum}" if isinstance(value, str) else None

    rows = [
        {"step": step, "n": count(cells.get("n")), "excluded": count(cells.get("excluded"))}
        for step, cells in flow.items()
        if isinstance(cells, dict)
    ]
    public, verdict = guard_output({"status": "ok", "data": {"cohort_flow": rows}}, ctx)
    if verdict == "blocked":
        return []
    return [
        FlowStep(step=row["step"], n=row["n"] if type(row["n"]) is int else None,
                 excluded=row["excluded"] if type(row["excluded"]) is int else None)
        for row in public["data"]["cohort_flow"]
    ]


def _pinned_build(ctx: ToolContext, call: dict) -> tuple[dict, bool]:
    cutoff = call.get("builder_definition_count")
    path = call["arguments"]["table_path"]
    matches = [b for b in read_builder_definitions(ctx)[:cutoff] if b.get("path") == path]
    ambiguous = cutoff is None and len(matches) > 1
    return (matches[-1] if matches and not ambiguous else {}), ambiguous


def _replicate(database: str, ctx: ToolContext, call: dict, selected: dict, primary: _Effect) -> _DatabaseResult:
    from .registry import dispatch
    from .restricted_clearance import _replay_authority, outcome_clearance
    from .tools_data import BuildTableParams, ConceptColumn, _output_names

    table = call["table"]
    columns = [*table.get("concepts", []), *table.get("outcomes", [])]
    design = BuildTableParams.model_validate(table) if columns else None
    if design and (refusal := outcome_clearance(ctx, design)):
        return _DatabaseResult(status="not_estimable", reason=refusal.error_code)
    source = bind_demo_source(database)
    if source is None:
        return _DatabaseResult(status="source_unavailable", reason="no_verified_source")

    keys = [column if isinstance(column, str) else column["key"] for column in columns]
    target = replace(ctx, source=source)
    gaps = _coverage(target, keys)
    if "absent" in gaps.values():
        return _DatabaseResult(status="concept_unavailable", reason="registered_mapping_missing", concept_gaps=gaps)

    # The exact same build and method arguments are valid inside this isolated
    # run. Private tables and subsidiary figures disappear with the workspace.
    with TemporaryDirectory(
        prefix=".replication-", dir=ctx.workspace.parent
    ) as directory:
        work = Path(directory) / "work"
        private_dir = Path(directory) / "private"
        work.mkdir(mode=0o700)
        private_dir.mkdir(mode=0o700)
        target = replace(target, workspace=work, private_dir=private_dir)
        token = _replay_authority.set((work, design))
        try:
            built = dispatch("pe_data_build_table", table, target)
        finally:
            _replay_authority.reset(token)
        if built["status"] != "ok":
            if built.get("error_code") == "pe_column_unavailable":
                column = built["data"].get("column")
                if column in keys:
                    gaps[column] = "missing_is_unknown"
                return _DatabaseResult(status="concept_unavailable", reason="concept_producer_unavailable",
                                       concept_gaps=gaps)
            return _DatabaseResult(status="not_estimable", reason="guard_blocked" if built["guard"] == "blocked"
                                   else "table_build_failed", concept_gaps=gaps)
        slots = [ConceptColumn(**c) for c in columns if isinstance(c, dict)]
        names = _output_names(slots) + [c for c in columns if isinstance(c, str)]
        keys.extend(names)
        for key, meta in built["data"].get("columns", {}).items():
            if key in keys and meta.get("non_missing") in {None, f"<{ctx.config.min_cell}"}:
                gaps[key] = "missing_is_unknown"
        n = built["data"].get("n_rows")
        p = built["data"].get("path")
        flow = _cohort_flow(built["data"], ctx) if p == call["arguments"]["table_path"] else []
        if type(n) is not int or n < 10:
            return _DatabaseResult(status="not_estimable", reason="small_cell", concept_gaps=gaps, cohort_flow=flow)
        if p != call["arguments"]["table_path"]:
            return _DatabaseResult(status="not_estimable", reason="table_receipt_mismatch", concept_gaps=gaps)
        pinned, ambiguous = _pinned_build(ctx, call)
        spec = latest_protocol(ctx, p, call)
        bound = call.get("idea_id") or call.get("spec_hash")
        if (spec or bound) and (spec is None or ambiguous):
            return _DatabaseResult(
                status="not_estimable", reason="primary_definitions_unavailable", concept_gaps=gaps,
                cohort_flow=flow,
            )
        if issue := absence_issue(pinned, built["data"], names):
            return _DatabaseResult(status="not_estimable", concept_gaps=gaps, cohort_flow=flow, **issue)
        left = definition_digests(pinned, cross_db=True)
        diffs = diff_definitions(left, built["data"], cross_db=True)
        if spec:
            records = {r["key"]: r for r in built["data"].get("definitions", ())}
            primary_records = {r["key"]: r for r in (pinned or {}).get("definitions", ())}
            table_cols = spec.table().concepts
            secondary_keys = (primary_records.keys() | records.keys()) - {c.key for c in table_cols}
            cols = (*table_cols, *(e.outcome for e in (spec.endpoints or ())))
            for c, name in zip(cols, _output_names(cols), strict=True):
                reasons = diffs.get(name, diffs.get(c.key, ()))
                definition_records = ()
                if c in table_cols or c.key in secondary_keys:
                    definition_records = (primary_records.get(name, primary_records.get(c.key, {})), records.get(name, records.get(c.key, {})))
                for record in definition_records:
                    if c.aggregation is not None and c.aggregation != record.get("aggregation"):
                        reasons = ("aggregation_mismatch", *reasons)
                    if c.key in {"los_icu", "los_hosp"}:
                        censoring = (record.get("rule_elements") or {}).get("censoring") or {}
                        if censoring.get("value") != c.los_death or censoring.get("applied") is not True:
                            reasons = (*reasons, "los_death_mismatch")
                for r in reasons:
                    if getattr(c, _ALIAS.get(r[:-9], r[:-9]), None):
                        return _DatabaseResult(
                            status="not_estimable",
                            reason="frozen_aggregation_mismatch" if r == "aggregation_mismatch" else "frozen_definition_mismatch",
                            concept_gaps=gaps,
                            definition_differences=diffs,
                            cohort_flow=flow,
                        )
        fitted = dispatch(call["tool"], call["arguments"], target)

    if fitted["status"] != "ok":
        reason = "guard_blocked" if fitted["guard"] == "blocked" else "method_failed"
        if fitted.get("error_code") == "method_small_cell":
            reason = "small_cell"
        return _DatabaseResult(status="not_estimable", reason=reason, concept_gaps=gaps, cohort_flow=flow)
    coordinate = selected["id"].partition("_")[2]
    match = next((item for item in fitted["data"].get("estimates", [])
                  if item["id"].partition("_")[2] == coordinate and item.get("label") == selected["label"]), {})
    effect = _effect(match)
    if effect is None or effect.measure != primary.measure:
        reason = "small_cell" if match.get("unsupported_reason") == "small_cell" else "estimate_unavailable"
        return _DatabaseResult(status="not_estimable", reason=reason, concept_gaps=gaps, cohort_flow=flow)
    return _DatabaseResult(
        status="replicated_estimate", **effect.model_dump(), concept_gaps=gaps,
        definition_differences=diffs,
        direction=effect.direction,
        direction_agreement=effect.direction == primary.direction if primary.direction is not None else None,
        ci_overlap=effect.ci_low <= primary.ci_high and primary.ci_low <= effect.ci_high,
        cohort_flow=flow,
    )


def _pool(effects: list[_Effect]) -> _Pooled:
    measure = effects[0].measure
    if len(effects) < 2:
        return _Pooled(databases_pooled=0, reason="fewer_than_two_estimates", measure=measure)
    ratio = measure.lower() in _RATIOS
    points, standard_errors = [], []
    for effect in effects:
        point, low, high = effect.estimate, effect.ci_low, effect.ci_high
        if ratio:
            point, low, high = math.log(point), math.log(low), math.log(high)
        points.append(point)
        standard_errors.append((high - low) / (2 * _CRITICAL))
    try:
        pooled = compute_meta_analysis(points, standard_errors, tau_method="dl")
        summary = {key: math.exp(pooled[key]) if ratio else pooled[key] for key in ("estimate", "ci_low", "ci_high")}
        return _Pooled(databases_pooled=pooled["n_databases"], method=pooled["tau_method"], **summary,
                       i_squared=pooled["i_squared"], tau_squared=pooled["tau_squared"], measure=measure,
                       scale="log" if ratio else "identity")
    except (ArithmeticError, ValueError):
        return _Pooled(databases_pooled=0, reason="pooling_failed", measure=measure)


def _concordance(rows: list[_DatabaseResult]) -> _Concordance:
    direction = all(row.direction_agreement for row in rows) if any(
        row.direction_agreement is not None for row in rows) else None
    overlap = all(row.ci_overlap for row in rows) if rows else None
    verdict = "discordant" if False in (direction, overlap) else "concordant" if direction and overlap else "insufficient"
    return _Concordance(verdict=verdict, direction_agreement=direction, ci_overlap=overlap)


def _replay_targets(database, targets, ctx, call, selected, primary):
    from .tools_results import _workspace_lock

    states: dict[str, DatabaseState] = {database: "done"}
    states.update(dict.fromkeys(targets, "queued"))
    rows = {}
    with _workspace_lock(ctx.workspace):
        write_replication_progress(ctx.workspace, states)
        for index, db in enumerate(targets):
            states[db] = "running"
            write_replication_progress(ctx.workspace, states)
            try:
                row = _replicate(db, ctx, call, selected, primary)
            except Exception:
                states.update(dict.fromkeys(targets[index:], "failed"))
                write_replication_progress(ctx.workspace, states)
                raise
            rows[db] = row
            states[db] = "done" if row.status == "replicated_estimate" else "failed"
            write_replication_progress(ctx.workspace, states)
    return rows


def _run(params: _Params, ctx: ToolContext) -> ToolResult:
    from .registry import dispatch

    found = _primary(ctx, params.estimate_ref)
    if isinstance(found, str):
        return ToolResult(status="error", error_code="not_replicable",
                          summary="The selected analysis cannot be replayed.", data={"reason": found})
    call, selected, primary = found
    roster = dispatch("pe_data_sources", {}, ctx)
    if roster["status"] != "ok":
        return ToolResult(status="error", error_code="source_roster_unavailable",
                          summary="The registered source roster could not be read.")
    database = _database(call["database"])
    available = {_database(value) for value in roster["data"]["available_databases"]}
    requested = available if params.databases is None else {_database(value) for value in params.databases}
    if requested - available - {database}:
        return ToolResult(status="error", error_code="unknown_database",
                          summary="Select databases from the registered source roster.")
    rows = _replay_targets(database, sorted(requested - {database}), ctx, call, selected, primary)
    estimates = [row for row in rows.values() if row.status == "replicated_estimate"]
    effects = [primary, *(_Effect.model_validate(row.model_dump(include=set(_Effect.model_fields))) for row in estimates)]
    report = ReplicationReport(primary_database=database, primary_term=selected["label"], method=selected["method"],
                               primary=primary, databases=rows, pooled=_pool(effects), concordance=_concordance(estimates),
                               primary_cohort_flow=_cohort_flow(_pinned_build(ctx, call)[0], ctx))
    coordinate = uuid4().hex[:16].translate(str.maketrans("0123456789", "ghijklmnop"))
    relative = f"{_DIRECTORY}/{coordinate}.json"
    path = ctx.workspace / relative
    if path.parent.resolve() != path.parent:
        raise ValueError("Unsafe replication artifact directory")
    result = ToolResult(status="ok", summary=f"Cross-database replication verdict is {report.concordance.verdict}.",
                        data=report.model_dump(mode="json"), files=[relative])
    if guard_output(result.model_dump(mode="json"), ctx)[1] != "passed":
        return ToolResult(status="error", error_code="replication_artifact_unsafe",
                          summary="The replication artifact did not pass the privacy guard.")
    atomic_write(path, json.dumps(result.data, indent=2, allow_nan=False) + "\n")
    return result


def __getattr__(name: str) -> tuple[ToolSpec, ...]:
    if name != "TOOLS":
        raise AttributeError(name)
    tools_data = import_module(f"{__package__}.tools_data")

    # The tool has no analysis surface without the native table provider.
    if not any(tool.name == "pe_data_build_table" for tool in tools_data.TOOLS):
        return ()
    from .validators_replication import TOOL

    return (
        ToolSpec("pe_replicate_across_dbs", "replicate",
                 "Replay registered table-bound method in other bound DBs. Note gaps/concordance.",
                 _Params, _run, mutating=True),
        TOOL,
    )
