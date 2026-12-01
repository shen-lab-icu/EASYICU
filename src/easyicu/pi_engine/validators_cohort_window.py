"""Check recorded cohort-predicate windows and event-time units."""

from collections.abc import Mapping
from math import inf
import re

from .validators import _finding

_STAY = re.compile(r"(?:^|_)(?:whole_stay|stay_level|entire_stay)(?:$|_)")
_BASIS = re.compile(r"hours(?:_from_[a-z0-9_]+)?")
_HOURS = {"h", "hr", "hrs", "hour", "hours"}
_SCOPE = ("representation_transform", "summary_scope", "scope", "basis")
_TIME = ("time_unit", "event_time_unit")


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _token(value):
    text = value if isinstance(value, str) else ""
    return re.sub(r"[\s-]+", "_", text.strip().casefold())


def _bounds(window):
    window = _mapping(window)
    start, end = window.get("start_hours"), window.get("end_hours")
    if {type(start), type(end)} <= {int, float} and -inf < start < end < inf:
        return start, end
    return None


def _window_signature(window):
    window = _mapping(window)
    bounds = _bounds(window)
    clip = window.get("clip", {})
    if bounds is None or not isinstance(clip, Mapping):
        return None
    basis = _token(window.get("basis", "hours")).removeprefix("hours_from_")
    origin = _token(window.get("origin")).removeprefix("hours_from_")
    origins = {origin, basis} - {"", "hours"}
    start, end = clip.get("start", "none"), clip.get("end")
    clipping = _token(start), "none" if end is None else _token(end)
    return bounds, origins or {"icu_admission"}, clipping


def _signature(row):
    return row.get("key"), row.get("action"), _window_signature(row.get("window"))


def _issue(reason, index=""):
    code = f"cohort_{reason}"
    pointer = f"receipts/analysis_calls.json#/criteria{index}"
    return _finding(code, code.replace("_", " "), "Use bounded hours.", pointer)


def _predicate_issues(row, source, column, time_cols, declared, defs, variables):
    window = row.get("window")
    sources = (row.get("source_window"), row.get("column_window"), source.get("window"))
    applied = [item for item in sources if item is not None]
    windows = (window, *applied, source.get("timing"))
    metadata = [_mapping(item) for item in windows]
    labels = [meta.get(k) for meta in (row, source, *metadata) for k in _SCOPE]
    whole_stay = window is None or row.get("whole_stay") is True
    if whole_stay or any(_STAY.search(_token(v)) for v in (column, *labels, *windows)):
        yield "whole_stay_substitution"
    elif declared is None or any(_window_signature(w) != declared for w in applied):
        yield "predicate_window_mismatch"
    units = [meta.get(k) for meta in (row, source) for k in _TIME]
    event = row.get("event_time_column") or column
    if isinstance(event, str):
        unit = time_cols.get(event)
        units.append(unit)
        if unit is None and row.get("event_time_column"):
            for record in (defs.get(event, {}), _mapping(variables.get(event))):
                units.extend(record.get(k) for k in (*_TIME, "unit", "units"))
                metadata.append(_mapping(record.get("timing")))
    for meta in metadata:
        basis = meta.get("basis")
        if basis is not None and not _BASIS.fullmatch(_token(basis)):
            units.append(basis)
        units.extend(meta.get(k) for k in (*_TIME, "unit", "units"))
    if any(unit is not None and _token(unit) not in _HOURS for unit in units):
        yield "predicate_non_hour_unit"


def cohort_window_issues(build, rules, protocol):
    context = _mapping(build.get("population_context"))
    raw = rules.get("criteria", _mapping(context.get("population")).get("criteria"))
    criteria = list(raw.values()) if isinstance(raw, Mapping) else raw
    mismatch = "predicate_window_mismatch"
    if criteria is not None and not isinstance(criteria, list):
        yield _issue(mismatch)
        return
    defs = {}
    for definition in build.get("definitions") or ():
        if isinstance(key := _mapping(definition).get("key"), str):
            defs[key] = definition
    time_cols = _mapping(_mapping(rules.get("landmark")).get("time_columns"))
    variables = _mapping(context.get("variables"))
    actual = []
    for i, criterion in enumerate(criteria or (), 1):
        row = _mapping(criterion)
        signature = _signature(row)
        key, action, declared = signature
        if not _token(key) or action not in ("include", "exclude"):
            yield _issue(mismatch, f"/{i}")
            continue
        actual.append(signature)
        column = row.get("source_column") or row.get("column")
        source = defs.get(column, {}) if isinstance(column, str) else {}
        for reason in _predicate_issues(
            row, source, column, time_cols, declared, defs, variables
        ):
            yield _issue(reason, f"/{i}")
    if protocol and actual != [
        _signature(c.model_dump()) for c in protocol.population.criteria
    ]:
        yield _issue(mismatch)
