"""Compare a reported estimate with its own guarded method and build receipts."""

import re
from collections.abc import Iterator

from easyicu.research_agent.concept_dict_audit import compute_concept_dict_fingerprint
from easyicu.research_agent.mcp_policy import is_identifier_column

from .builder_context import population_context_from_build
from .builder_definitions import _public_version as _pub, is_definition_record
from .contracts import ResultsDocument, ToolContext
from .discovery_safeguards import latest_protocol
from .registry import all_tools
from .tools_data import BuildTableParams, _output_names
from .validators import _resolve_db
from .validators_w2 import _count_range, _measure

_PIN = re.compile(
    r"(?<![\w@:-])([\w:-]+)@([0-9a-fA-F]{40}|v?\d+(?:\.\d+)*|[A-Za-z][\w-]*(?:\.\d+)*)(?![\w@:-]|\.\w)"
)
_WINDOW_BASES = ("hours_from_icu_admission", "hours_from_hospital_admission")
_NEGATIVE = ("explicit_negative", "positive_only_event")
_FIXED = {"pe_methods_" + m for m in ("cox", "logistic", "linear", "psm", "iptw")}


def _records(rows: object, key: str) -> bool:
    return isinstance(rows, list) and all(
        isinstance(row, dict) and isinstance(row.get(key), str) and row[key].strip()
        for row in rows
    )


def _valid_window(window, want=...):
    if not isinstance(window, dict) or window.get("basis") not in _WINDOW_BASES:
        return window == "stay-level" and want in (None, ...)
    start, end = window.get("start_hours"), window.get("end_hours", False)
    bounds = (start,) if end is None else (start, end)
    finite = all(type(x) in (int, float) and abs(x) < float("inf") for x in bounds)
    if want is not ...:
        return want and start == want.start_hours and end == want.end_hours
    return finite and (end is None or start < end)


def bound_findings(
    doc: ResultsDocument, ctx: ToolContext, journal: dict
) -> Iterator[str]:
    journal = journal if isinstance(journal, dict) else {}
    calls, builds = journal.get("analyses"), journal.get("builder_definitions", [])
    bad = not (_records(calls, "tool") and _records(builds, "path"))
    bad = bad or any(not _records(b.get("definitions"), "key") for b in builds)
    for call in () if bad else calls:
        if call["tool"] == "pe_sandbox_run_python":
            bad |= "estimates" in call
        else:
            args = call.get("effective_arguments")
            bad |= not call["tool"].startswith("pe_methods_")
            bad |= not isinstance(args, dict) or not args.get("table_path")
            bad |= not _records(call.get("estimates"), "id")
            bad |= (
                "builder_definition_count" not in call or "source_binding" not in call
            )
    if bad:
        yield "evidence_unavailable"
        return
    pins = [(d, _PIN.findall(d.note or "")) for d in doc.definitions]
    methods = {s.name: s.params for s in all_tools(ctx.config)}
    checked = set()
    for item in doc.estimates:
        if not item.supported:
            continue
        keys = ("id", "endpoint_id", "variant_id")
        matches = [
            (call, row)
            for call in calls
            for row in call.get("estimates", ())
            if all(row.get(k) == getattr(item, k) for k in keys)
        ]
        if len(matches) != 1:
            yield "evidence_unavailable"
            continue
        call, row = matches[0]
        args = call["effective_arguments"]
        methods[call["tool"]].model_validate(args)
        path, model = args.get("table_path"), args.get("model", {})
        covs = model.get("covariates") or () if isinstance(model, dict) else None
        ok_m = isinstance(covs, (list, tuple, set)) and row.get("measure") is not None
        if not isinstance(path, str) or not ok_m:
            yield "evidence_unavailable"
            continue
        source = ctx.source.get("registry_entry_sha256")
        if call.get("source_binding", "") != source or (
            call.get("database")
            and _resolve_db(call["database"]) != _resolve_db(doc.database)
        ):
            yield "evidence_unavailable"
            continue
        for key in ("n", "events"):
            actual, reported = row.get(key), getattr(item, key)
            if reported is not None and type(actual) is not int:
                yield "evidence_unavailable"
            if type(actual) is int and reported is not None:
                lo, hi = _count_range(actual, ctx.config.round_to)
                if not lo <= reported <= hi:
                    yield "cohort_flow_mismatch"
        if _measure(row["measure"]) != _measure(item):
            yield "unit_scale_mismatch"
        if item.endpoint_id or item.variant_id or call.get("spec_hash"):
            if not all(call.get(k) for k in ("recorded_at", "spec_hash", "idea_id")):
                yield "evidence_unavailable"
                continue
            spec = latest_protocol(ctx, path, call)
            selected = {e.id: e.measure for e in spec.endpoints or []} if spec else {}
            if not spec or (item.endpoint_id and item.endpoint_id not in selected):
                yield "evidence_unavailable"
            elif item.endpoint_id and _measure(selected[item.endpoint_id]) != _measure(
                item
            ):
                yield "unit_scale_mismatch"
        target = model.get("outcome") or model.get("event")
        terms = (set(covs) | {model.get("exposure"), model.get("treatment")}) - {None}
        if target in terms or any(is_identifier_column(term) for term in terms):
            yield "analysis_leakage"
        ordinal = call.get("builder_definition_count")
        if type(ordinal) is not int or not 0 <= ordinal <= len(builds):
            yield "evidence_unavailable"
            continue
        build = next((b for b in reversed(builds[:ordinal]) if b["path"] == path), None)
        fingerprint = (build or {}).get("concept_dict_fingerprint")
        identity = compute_concept_dict_fingerprint().to_dict()
        if (
            not build
            or build.get("source_binding", "") != source
            or not build["definitions"]
            or not _records([build.get("population_context")], "generation")
            or not (population := population_context_from_build(build))
            or _resolve_db(population["database"]) != _resolve_db(doc.database)
            or not isinstance(fingerprint, dict)
            or fingerprint != dict(identity, computed_at=fingerprint.get("computed_at"))
        ):
            yield "evidence_unavailable"
            continue
        modeled = (terms | {target}) - {None}
        keys = [r["key"] for r in build["definitions"]]
        definitions = {r["key"]: r for r in build["definitions"]}
        if any(keys.count(k) != 1 for k in modeled) or not all(
            is_definition_record({"population_rules": {}, **r})
            and (r["key"] not in terms | {target} or _valid_window(r["window"]))
            for r in definitions.values()
        ):
            yield "evidence_unavailable"
            return
        scopes = dict(exposure=terms, outcome={target}, covariate=set(covs))
        for index, (definition, tokens) in enumerate(pins):
            window = definitions.get(definition.variant, {}).get("window")
            key = definition.key
            if isinstance(window, dict) and window.get("concept_key") == key:
                key = definition.variant
            executed = definitions.get(key)
            if not executed or key not in scopes.get(definition.role, definitions):
                if definition.absence_coded_negative:
                    yield "evidence_unavailable"
                continue
            checked.add(index)
            identity, _, default = executed.get("definition_id", "").partition("@")
            code_list = executed.get("rule_elements", {}).get("code_list", {})
            version = code_list.get("value")
            if tokens and code_list.get("origin") == "engine_default":
                table = call.get("table") or {}
                columns = (*table.get("concepts", ()), *table.get("outcomes", ()))
                version = (
                    None
                    if any(
                        (c.get("as_name") or c.get("key")) == executed["key"]
                        and (c.get("definition_versions") or {}).get(identity)
                        is not None
                        for c in columns
                    )
                    else default
                )
            elif isinstance(version, dict):
                identity, _, version = version.get("definition_id", "").partition("@")
            references = dict(
                ref.split("@", 1) for ref in executed.get("definition_references", {})
            )
            for concept, pin in tokens:
                actual = references.get(concept, version if concept == identity else "")
                if (
                    not code_list.get("applied")
                    or not version
                    and concept not in references
                ):
                    yield "evidence_unavailable"
                elif str(_pub(pin)) != str(_pub(actual)):
                    yield "definition_mismatch"
            if (
                definition.absence_coded_negative
                and executed.get("absence_semantics") not in _NEGATIVE
            ):
                yield "definition_mismatch"
        if call["tool"] in _FIXED:
            snapshots = []
            for snapshot in (journal["tables"][path], call["table"]):
                table = BuildTableParams.model_validate(snapshot)
                columns = [*table.concepts, *table.outcome_columns()]
                named = dict(zip(_output_names(columns), columns, strict=True))
                snapshots.append({k: named[k].window for k in modeled & named.keys()})
            expected, copied = snapshots
            if expected != copied or path in {b["path"] for b in builds[ordinal:]}:
                yield "evidence_unavailable"
                continue
            windows = {k: definitions[k]["window"] for k in modeled}
            if len({w["basis"] for w in windows.values() if isinstance(w, dict)}) > 1:
                yield "evidence_unavailable"
                continue
            outcome = definitions.get(target, {}).get("window")
            for term in terms:
                exposure = definitions.get(term, {}).get("window")
                if (
                    isinstance(exposure, dict)
                    and isinstance(outcome, dict)
                    and exposure["basis"] == outcome.get("basis")
                ):
                    end, start = exposure.get("end_hours"), outcome.get("start_hours")
                    if end is None or end > start:
                        yield "outcome_before_exposure"
                        break
            else:
                for key in modeled:
                    if not _valid_window(windows[key], expected[key]):
                        yield "evidence_unavailable"
    if any(tokens and index not in checked for index, (_, tokens) in enumerate(pins)):
        yield "evidence_unavailable"
