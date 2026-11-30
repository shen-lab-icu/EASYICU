"""Compare a reported estimate with its own guarded method and build receipts."""

import re
from collections.abc import Iterator

from easyicu.research_agent.mcp_policy import is_identifier_column

from .builder_definitions import _public_version
from .contracts import ResultsDocument, ToolContext
from .discovery_safeguards import latest_protocol
from .validators import _resolve_db
from .validators_w2 import _count_range, _measure

_PIN = re.compile(r"(?<![\w@:-])([\w:-]+)@([\w-]+(?:\.[\w-]+)*)(?![\w@:-])")
_FIXED = {"pe_methods_cox", "pe_methods_logistic", "pe_methods_linear"}


def bound_findings(
    doc: ResultsDocument, ctx: ToolContext, journal: dict
) -> Iterator[str]:
    calls = journal["analyses"]
    builds = journal.get("builder_definitions", [])
    if not isinstance(calls, list) or not isinstance(builds, list):
        raise ValueError("Invalid analysis journal")
    pins = [(d, _PIN.findall(d.note or "")) for d in doc.definitions]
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
            if matches or item.endpoint_id or item.variant_id:
                yield "evidence_unavailable"
            continue
        call, row = matches[0]
        args = call["effective_arguments"]
        path, model = args["table_path"], args.get("model", {})
        source = ctx.source.get("registry_entry_sha256")
        if call.get("source_binding") != source or (
            call.get("database")
            and _resolve_db(call["database"]) != _resolve_db(doc.database)
        ):
            yield "evidence_unavailable"
            continue
        for key in ("n", "events"):
            actual, reported = row.get(key), getattr(item, key)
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
        terms = (set(model.get("covariates") or ()) | {model.get("exposure")}) - {None}
        if target in terms or any(is_identifier_column(term) for term in terms):
            yield "analysis_leakage"
        ordinal = call["builder_definition_count"]
        if type(ordinal) is not int or not 0 <= ordinal <= len(builds):
            yield "evidence_unavailable"
            continue
        build = next((b for b in reversed(builds[:ordinal]) if b["path"] == path), {})
        if build.get("source_binding") != source and build:
            yield "evidence_unavailable"
            continue
        definitions = {r["key"]: r for r in build.get("definitions", ())}
        for index, (definition, tokens) in enumerate(pins):
            key = definition.variant or definition.key
            if key not in terms | {target} or not (executed := definitions.get(key)):
                continue
            checked.add(index)
            identity, _, default = executed.get("definition_id", "").partition("@")
            code_list = executed.get("rule_elements", {}).get("code_list", {})
            version = code_list.get("value")
            if tokens and code_list.get("origin") == "engine_default":
                table = call["table"] or {}
                columns = (*table.get("concepts", ()), *table.get("outcomes", ()))
                version = (
                    None
                    if any(c.get("definition_versions") for c in columns)
                    else default
                )
            for concept, pin in tokens:
                if not identity or not code_list.get("applied") or not version:
                    yield "evidence_unavailable"
                elif concept != identity or str(_public_version(pin, pin)) != str(
                    version
                ):
                    yield "definition_mismatch"
            if (
                definition.absence_coded_negative
                and executed.get("absence_semantics") == "missing_is_unknown"
            ):
                yield "definition_mismatch"
        if call["tool"] in _FIXED:
            outcome = definitions.get(target, {}).get("window")
            for term in terms:
                exposure = definitions.get(term, {}).get("window")
                if (
                    isinstance(exposure, dict)
                    and isinstance(outcome, dict)
                    and (
                        exposure.get("basis")
                        and exposure["basis"] == outcome.get("basis")
                        and exposure["end_hours"] > outcome["start_hours"]
                    )
                ):
                    yield "outcome_before_exposure"
    if any(tokens and index not in checked for index, (_, tokens) in enumerate(pins)):
        yield "evidence_unavailable"
