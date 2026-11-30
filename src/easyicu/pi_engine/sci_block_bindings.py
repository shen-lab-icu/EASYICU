"""Compare a reported estimate with its own guarded method and build receipts."""

import math
import re
from collections.abc import Iterator

from easyicu.research_agent.mcp_policy import is_identifier_column

from .builder_definitions import _public_version as _pub
from .contracts import ResultsDocument, ToolContext
from .discovery_safeguards import latest_protocol
from .validators import _resolve_db
from .validators_w2 import _count_range, _measure

_PIN = re.compile(
    r"(?<![\w@:-])([\w:-]+)@(v?\d+(?:\.\d+)*|[0-9a-fA-F]{40}|[A-Za-z][\w-]*(?:\.\d+)*)(?![\w@:-]|\.[A-Za-z])"
)
_FIXED = {"pe_methods_" + m for m in ("cox", "logistic", "linear", "psm", "iptw")}


def _dicts(v: object, k: str = "") -> bool:
    return isinstance(v, list) and all(
        isinstance(r, dict) and (not k or isinstance(r.get(k), str)) for r in v
    )


def _pin_issue(ex: dict, call: dict, concept: str, pin: str) -> str | None:
    cl = ex.get("rule_elements", {}).get("code_list", {})
    if not isinstance(cl, dict) or not cl.get("applied"):
        return "evidence_unavailable"
    pv, refs = str(_pub(pin)), ex.get("definition_references")
    if isinstance(refs, dict):
        p = f"{concept}@"
        if rv := {str(_pub(k[len(p) :])) for k in refs if k.startswith(p)}:
            return None if pv in rv else "definition_mismatch"
    ident, _, default = (ex.get("definition_id") or "").partition("@")
    tbl = call.get("table") if isinstance(call.get("table"), dict) else {}
    cols = (*tbl.get("concepts", ()), *tbl.get("outcomes", ()))
    by_k = {c.get("as_name") or c.get("key"): c for c in cols if isinstance(c, dict)}
    key = ex.get("key")
    col_pins = by_k.get(key, {}).get("definition_versions")
    if cl.get("origin") == "engine_default":
        ver = None if col_pins else default or None
    elif isinstance(val := cl.get("value"), dict):
        ci, _, cv = (val.get("definition_id") or "").partition("@")
        ident, ver = ci or ident, cv or default or None
    else:
        ver = str(val) if val is not None else None
    cp = col_pins if isinstance(col_pins, dict) else {}
    req = cp.get(ident) or cp.get(key)
    if ver and req is not None and str(_pub(req)) != str(_pub(ver)):
        ver = None
    if not ident or not ver:
        return "evidence_unavailable"
    return None if concept == ident and pv == str(_pub(ver)) else "definition_mismatch"


def bound_findings(
    doc: ResultsDocument, ctx: ToolContext, journal: dict
) -> Iterator[str]:
    is_d = isinstance(journal, dict)
    calls = journal.get("analyses") if is_d else None
    builds = journal.get("builder_definitions", []) if is_d else None
    bad = not (_dicts(calls, "tool") and _dicts(builds, "path"))
    bad = bad or any(not _dicts(b.get("definitions"), "key") for b in builds)
    for c in () if bad else calls:
        t, ea = c["tool"].strip(), c.get("effective_arguments")
        ok_e = isinstance(ea, dict) and _dicts(c.get("estimates"))
        bad |= not t or (t != "pe_sandbox_run_python" and not ok_e)
    if bad:
        yield "evidence_unavailable"
        return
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
            yield "evidence_unavailable"
            continue
        call, row = matches[0]
        args = call["effective_arguments"]
        path, model = args.get("table_path"), args.get("model", {})
        covs = model.get("covariates") or () if isinstance(model, dict) else None
        ok_m = isinstance(covs, (list, tuple, set)) and row.get("measure") is not None
        if not isinstance(path, str) or not ok_m:
            yield "evidence_unavailable"
            continue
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
        terms = (set(covs) | {model.get("exposure"), model.get("treatment")}) - {None}
        if target in terms or any(is_identifier_column(term) for term in terms):
            yield "analysis_leakage"
        ordinal = call.get("builder_definition_count")
        if type(ordinal) is not int or not 0 <= ordinal <= len(builds):
            yield "evidence_unavailable"
            continue
        build = next((b for b in reversed(builds[:ordinal]) if b["path"] == path), None)
        if not build or build.get("source_binding") != source:
            yield "evidence_unavailable"
            continue
        definitions = {r["key"]: r for r in build["definitions"]}
        for index, (definition, tokens) in enumerate(pins):
            ex = definitions.get(definition.variant) or definitions.get(definition.key)
            if not ex:
                continue
            checked.add(index)
            for concept, pin in tokens:
                if issue := _pin_issue(ex, call, concept, pin):
                    yield issue
            if (
                definition.absence_coded_negative
                and ex.get("absence_semantics") == "missing_is_unknown"
            ):
                yield "definition_mismatch"
        if call["tool"] in _FIXED:
            outcome = definitions.get(target, {}).get("window")
            for term in terms:
                exposure = definitions.get(term, {}).get("window")
                if (
                    isinstance(exposure, dict)
                    and isinstance(outcome, dict)
                    and exposure.get("basis")
                    and exposure["basis"] == outcome.get("basis")
                ):
                    end, start = exposure.get("end_hours"), outcome.get("start_hours")
                    vals, nums = (start,) if end is None else (start, end), (int, float)
                    if not all(type(x) in nums and math.isfinite(x) for x in vals):
                        yield "evidence_unavailable"
                    elif end is None or end > start:
                        yield "outcome_before_exposure"
    if any(tokens and index not in checked for index, (_, tokens) in enumerate(pins)):
        yield "evidence_unavailable"
