"""Validate cohort-predicate windows and event-time units."""

from collections import Counter
from collections.abc import Mapping
import math
import re

from .discovery_safeguards import latest_protocol
from .validators import _finding

_WHOLE = {"stay_level", "whole_stay", "whole_stay_any_truthy", "entire_stay"}
_WCOL = re.compile(r"(?:^|_)(?:whole_stay|stay_level|entire_stay)(?:$|_)")
_HOUR = {"h", "hr", "hrs", "hour", "hours"}
_BASIS = re.compile(r"^hours(?:_from_[a-z0-9_]+)?$")
_TK, _WK = ("event_time_unit", "time_unit"), ("unit", "units", "event_time_unit")
_WKS = ("representation_transform", "summary_scope", "scope", "basis")


def _tok(v):
    return re.sub(r"[\s\-]+", "_", v.strip().casefold()) if isinstance(v, str) else ""


def _get(o, k):
    if isinstance(o, Mapping):
        return o.get(k)
    return getattr(o, k, None) if isinstance(k, str) else None


def _bounds(w):
    s, e = _get(w, "start_hours"), _get(w, "end_hours")
    nums = type(s) in (int, float) and type(e) in (int, float)
    return (float(s), float(e)) if nums and math.isfinite(e - s) and s < e else None


def _bad_unit(m, uk):
    if not isinstance(m, Mapping):
        return False
    b = m.get("basis")
    bad_b = b is not None and not _BASIS.fullmatch(_tok(b))
    return bad_b or any(m.get(k) is not None and _tok(m[k]) not in _HOUR for k in uk)


def _err(code, cid=""):
    loc = "receipts/analysis_calls.json#/criteria" + (f"/{cid}" if cid != "" else "")
    return _finding(code, code.replace("_", " "), "Use bounded hours.", loc)


def cohort_window_issues(build, rules=None, ctx=None, *, protocol=None):
    if not isinstance(build, Mapping):
        return
    defs = [d for d in (build.get("definitions") or ()) if isinstance(d, Mapping)]
    if not isinstance(rules, Mapping):
        rs = (d.get("population_rules") for d in (build, *defs))
        rules = next((r for r in rs if isinstance(r, Mapping)), {})
    if protocol is None and ctx is not None:
        p = build.get("path")
        protocol = latest_protocol(ctx, path=p if isinstance(p, str) else None)
    by_key = {d["key"]: d for d in defs if isinstance(d.get("key"), str)}
    tcols, raw = _get(rules.get("landmark"), "time_columns"), rules.get("criteria")
    if raw is not None and not isinstance(raw, (Mapping, list)):
        yield _err("cohort_predicate_window_mismatch")
        return
    bsig, wslots = Counter(), Counter()
    for cid, c in raw.items() if isinstance(raw, Mapping) else enumerate(raw or (), 1):
        if not isinstance(c, Mapping):
            yield _err("cohort_predicate_window_mismatch", cid)
            continue
        win, col = c.get("window"), c.get("source_column") or c.get("column")
        row = by_key.get(col) if isinstance(col, str) else None
        sw, rw = c.get("source_window") or c.get("column_window"), _get(row, "window")
        ws = (win, c, sw, rw)
        vals = {_tok(x) for x in ws} | {_tok(_get(x, k)) for x in ws for k in _WKS}
        hit = c.get("whole_stay") is True or win is None or _WCOL.search(_tok(col))
        if hit or (_WHOLE & vals):
            wslots[(c.get("key"), c.get("action"))] += 1
            yield _err("cohort_whole_stay_substitution", cid)
        elif (req := _bounds(win)) is None:
            yield _err("cohort_predicate_window_mismatch", cid)
        else:
            bsig[(c.get("key"), c.get("action"), req)] += 1
            if any(_bounds(x) != req for x in (sw, rw) if x is not None):
                yield _err("cohort_predicate_window_mismatch", cid)
        ck = c.get("event_time_column") or col
        ps = [(c, _TK), (win, _WK), (row, _TK), (_get(row, "timing"), _WK), (rw, _WK)]
        if isinstance(ck, str):
            ps.append((tcols, (ck,)))
        if any(_bad_unit(m, k) for m, k in ps):
            yield _err("cohort_predicate_non_hour_unit", cid)
    pc, psig = _get(_get(protocol, "population"), "criteria"), Counter()
    for c in pc if protocol is not None and isinstance(pc, (list, tuple)) else ():
        slot = (_get(c, "key"), _get(c, "action"))
        if wslots[slot] > 0:
            wslots[slot] -= 1
        elif (b := _bounds(_get(c, "window"))) is not None:
            psig[(*slot, b)] += 1
    if protocol is not None and psig != bsig:
        yield _err("cohort_predicate_window_mismatch")
