"""Project tool results onto the model-visible aggregate surface."""

from __future__ import annotations

import base64
import datetime as _dt
import html
import json
import math
import re
import time
import xml.etree.ElementTree as ET
import zlib
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from struct import unpack_from
from typing import Any, Iterable, get_args
from urllib.parse import unquote, unquote_plus

from easyicu.concept.export_metadata import AbsenceSemantics
from easyicu.research_agent.authority import secret_redaction as redact

from .builder_context import population_context_from_build
from .builder_definitions import is_definition_record
from .catalog_egress import metadata_text
from .contracts import GuardStatus, ToolContext

_CIF_HOUR_GAP = 6
_CIF_DAY_GAP = 1
_CIF_GAPS = {"hours": _CIF_HOUR_GAP, "days": _CIF_DAY_GAP}
_COUNTS = frozenset({
    "n", "count", "counts", "denominator", "numerator", "events", "excluded",
    "missing", "non_missing", "nonmissing", "sample_size", "total_n", "total_count",
    "at_risk", "group_size", "cohort_size", "stays", "patients",
})
NO_PATIENT_COUNT = "unavailable (no patient identifier)"
_DENOMINATORS = frozenset(
    "n count denominator sample_size n_rows n_total total_n total_count cohort_size group_size stays patients".split()
)
_LABELS = frozenset(
    {
        "label",
        "group",
        "name",
        "step",
        "key",
        "term",
        "variable",
        "column",
        "dtype",
        "title",
    }
)
_STATS = frozenset(
    {
        "mean",
        "median",
        "sd",
        "variance",
        "rate",
        "percent",
        "proportion",
        "estimate",
        "lower",
        "upper",
        "ci_low",
        "ci_high",
        "p_value",
        "q25",
        "q75",
        "iqr",
        "se",
        "odds_ratio",
        "risk_difference",
        "hazard_ratio",
    }
)
_INTERVALS = frozenset({"ci", "confidence_interval", "bounds"})
_IDENTIFIER = re.compile(
    r"(?:^|_)(?:patient(?:_?unit_?stay|_?health_?system_?stay)?|subject|person|"
    r"hadm|icu_?stay|stay|admission|encounter|record|row|case)_?"
    r"(?:id|identifier|key|index|hash|number)(?:_|$)"
    r"|(?:^|_)(?:mrn|dob|ssn|uniquepid|pid|identifier|first_name|last_name|"
    r"patient_name|medical_record_number)(?:_|$)",
)
_HEX = re.compile(r"[\da-fA-F]{20,}")
_TIME_KEY = re.compile(
    r"(?:^|_)(?:(?:admit|disch(?:arge)?|in|out|chart|store|start|end|enter|death)_?time|(?:chart|birth|death)_?date|time|date|date_?time|dttm|time_?stamp|ts|dob|dod)(?:_|$)"
)
_TIME_OK = re.compile(
    r"^(?:time(?:_(?:origin|columns|zero|anchor|basis|unit|varying|to_event.*))?|date_range|zero_time_event_convention|window_.*_time)$|_(?:hours|h|days|d|minutes|min|kind|origin|columns|scale|n|count)$"
)
_TIME_VAL = re.compile(
    r"(?<!\d)(?<!\d\.)(?:\d{4}([-/._])(?:0?[1-9]|1[0-2])\1(?:0?[1-9]|[12]\d|3[01])|(?:0?[1-9]|[12]\d|3[01])([-/._])(?:0?[1-9]|[12]\d|3[01])\2\d{4}|(?:0?[1-9]|[12]\d|3[01])[\s-]+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[\s-]+\d{4}|\d{4}[\s-]+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[\s-]+(?:0?[1-9]|[12]\d|3[01])|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[\s-]+(?:0?[1-9]|[12]\d|3[01])(?:,\s*|\s+|\s*-\s*)\d{4})(?!\d)(?!\.\d)",
    re.I,
)
_SMALL_TEXT = re.compile(
    r"\b(?:(?:[a-z0-9_]+_)?(?:n|counts?|events|records|excluded|cases|subjects|patients|stays|denominator|numerator|missing)|n_[a-z0-9_]+|at_risk|group_size|cohort_size|sample_size|non_?missing)\s*[:=]\s*(\d+)\b|\b(\d+)\s+(?:patients?|subjects?|stays?|observations?|rows?|records?|events?|cases?)\b",
    re.I,
)
_ID_TOKEN = re.compile(r"(?<![\d.])\d{6,}(?!\d)")
_DC_RE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?(Z|[+-]\d\d:?\d\d)?")
_PDF_DT = re.compile(r"D:\d{14}(?:Z|[+-]\d\d(?:'\d\d'?)?)?")
_DC_D, _XNS = "{http://purl.org/dc/elements/1.1/}date", "{http://ns.adobe.com/xap/1.0/}"
_XMP_DT = {_DC_D, *(f"{_XNS}{t}Date" for t in ("Create", "Modify", "Metadata"))}
_S = "summary total totals overall cohort pooled all population combined full baseline"
_META_DATE = frozenset({"description", "definition", "model_version", "citation"})
# Ids of the tool's own artifacts (estimates, models, tables, figures). Their values are short labels that begin
# with a letter; a numeric, long or blob-like value stays a possible person identifier and is withheld.
_ARTIFACT_ID_KEYS = frozenset(
    {
        "id",
        "model_id",
        "estimate_id",
        "table_id",
        "figure_id",
        "analysis_id",
        "term_id",
        "variant_id",
        "definition_id",
        "concept_id",
    }
)
_ARTIFACT_ID_VALUE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}\Z")
_BASE64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
_WORD = r"(?:[A-Z]{2,6}|[A-Za-z][a-z]{1,30})"
_WORD_LIST = re.compile(
    rf"{_WORD}(?:/{_WORD})+"
)  # e.g. "IABP/LVAD/Impella", "warfarin/phenprocoumon"
_INLINE_COUNT = re.compile(
    r"\b(?:n|count|events|excluded)\s*[:=]\s*\d|"
    r"\b\d[\d,.]*\s+(?:patients?|subjects?|stays?|observations?|rows?|records?|events?)\b",
    re.I,
)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUMERIC_FIELDS = re.compile(rf"^\s*{_NUMBER}(?:[\s,;|]+{_NUMBER})*\s*$")
_FIGURE_METADATA_REJECT = re.compile(r".{65}|([,\t;|])[^\r\n]*[\r\n]+[^\r\n]*\1", re.S)
_FILE_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}\Z")
_COHORT_FLOW_FILE = re.compile(r"cohort_flow_([A-Za-z][A-Za-z0-9_-]{0,63})\.json\Z")
_SANDBOX_DIRECTORY = re.compile(r"sandbox-[a-f0-9]{32}\Z")
_LABEL = re.compile(r"[A-Za-z][A-Za-z_-]{0,31}\Z")
_ERROR_CODE = re.compile(r"[a-z][a-z_]{0,63}\Z")
_SANDBOX_BLOCKS = frozenset({"sandbox_output_blocked", "sandbox_artifact_blocked"})
_SANDBOX_REJECTIONS = frozenset({
    "unsafe_stream", "invalid_aggregate_shape", "invalid_aggregate_label", "invalid_count", "invalid_statistic",
})
_REASONS = frozenset({
    "small_cell", "rounded_count", "identifier_key", "row_like", "unsafe_text",
    "unsafe_stream", "unsafe_artifact", "output_blocked", "output_redacted", "timestamp_blocked", "secret_blocked",
})


def _normalize(key: str) -> str:
    key = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", key)
    return re.sub(
        r"[^a-z0-9]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()
    ).strip("_")


def _identifier(key: str) -> bool:
    normalized = _normalize(key)
    return normalized == "id" or _IDENTIFIER.search(normalized) is not None


def _time_key(key: str) -> bool:
    nk = _normalize(key)
    if key == "tte_time_zero@1":
        return False
    return _TIME_OK.search(nk) is None and _TIME_KEY.search(nk) is not None


def _time_val(v: Any, name: str = "") -> bool:
    num = type(v) is int or (type(v) is float and math.isfinite(v))
    ep = num and 10**9 <= v < 10**19 and len(str(int(v))) in (10, 13, 16, 19)
    if isinstance(v, _dt.date) or ep:
        return True
    if isinstance(v, str) and (ms := list(_TIME_VAL.finditer(v))):
        ok = all(m[1] == "-" and len(m[0]) == 10 for m in ms)
        ts = r"\b\d{1,2}:\d\d:\d\d\b|\b(?:[01]\d|2[0-3]):[0-5]\d\s+(?:on\s+)?\d{4}-\d\d-\d\d|(?<=\d{4}-\d\d-\d\d)(?:[t_]\d{1,2}:|(?!\s+\([1-9]:\d\d\s+matching\))[\s,@(/;\[-]+(?:at\s+)?\d{1,2}:\d\d)"
        return name not in _META_DATE or not ok or bool(re.search(ts, v, re.I))
    return False


def _secret_key(key: str) -> bool:
    return redact.is_sensitive_key(_normalize(key), include_generic_key=False)


def _secret_text(text: str) -> bool:
    prose = r"(?i:\bprior[ \t]+authorization)(?=[ \t]*:[ \t]+(?!(?i:bearer|basic|token|api[-_]?key)\b)[A-Z]?[a-z]+(?:[ \t]+[A-Z]?[a-z]+)*[.!?]?[ \t]*(?:$|[\r\n]))"
    text = re.sub(prose, "approval", text)
    if redact.string_contains_secret(text) or redact.redact_text_secrets(text) != text:
        return True
    provider = (
        r"(?<![A-Za-z0-9])(?:sk-[\w-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|"
        r"eyJ[\w-]{8,}(?:\.[\w-]{8,}){2})(?![A-Za-z0-9])"
    )
    marked = r"(?=[\w.+/=-]*[\d_+/=]|[A-Za-z.-]*[a-z][A-Za-z.-]*[A-Z])[\w.+/=-]{8,}"
    auth = rf"\b(?i:bearer)[ \t]+[\w.+/=-]{{8,}}|\b(?i:basic|token|api[-_]?key)[ \t]+{marked}"
    auth += rf"|\b(?i:authorization|proxy[-_]authorization)[ \t]*:[ \t]*[A-Za-z][\w.-]*[ \t]+{marked}"
    if re.search(provider, text, re.ASCII) or re.search(auth, text):
        return True
    assignment = rf"""[\w.-]+(?=["']?[ \t]*(?:=|:[\w.+/=-]{{8,}}|:[ \t]*(?:["'][\w.+/=-]{{8,}}|{marked})))"""
    return any(map(_secret_key, re.findall(assignment, text)))


def _artifact_id(key: str, value: Any) -> bool:
    return (
        _normalize(key) in _ARTIFACT_ID_KEYS
        and isinstance(value, str)
        and _ARTIFACT_ID_VALUE.fullmatch(value) is not None
        and not (_blob(value) or _time_val(value) or _secret_text(value)) and re.search(r"\d{5,}", value) is None
    )


def _blob(value: str) -> bool:
    if _HEX.search(value):
        return True
    return any(
        len(token) >= 64
        or any(char.isdigit() or char in "+/=" for char in token)
        or (
            any(char.islower() for char in token)
            and sum(char.isupper() for char in token) >= 4
        )
        for token in _BASE64.findall(value)
        if not _WORD_LIST.fullmatch(token)
    )


def _unsafe_text(value: str) -> bool:
    return (
        len(value) > 2000
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or "traceback" in value.lower()
        or _NUMERIC_FIELDS.fullmatch(value) is not None
        or _INLINE_COUNT.search(value) is not None
        or _secret_text(value)
        or _blob(value)
        or any(_identifier(key) for key in re.findall(r"[\w.-]+(?=\s*[:=,;|])", value))
    )


def safe_text(value: str) -> bool:
    return not _unsafe_text(value)


def safe_file_part(part: str) -> bool:
    """Check an artifact path component before disclosing its name."""
    bad = (_identifier(part.split('.', 1)[0]) or _blob(part) or _time_val(part) or any(map(_secret_key, part.split('.'))) or _secret_text(part))
    return bool(_FILE_PART.fullmatch(part)) and not (bad or re.search(r"\d{5,}", part))


def _safe_files(files: Any) -> bool:
    if not isinstance(files, list):
        return False
    for path in files:
        if not isinstance(path, str) or len(path) > 512 or _time_val(path):
            return False
        parts = path.split("/")
        if (
            len(parts) == 2
            and parts[0] == "results"
            and not _FILE_PART.fullmatch(parts[1])
            and (flow := _COHORT_FLOW_FILE.fullmatch(parts[1]))
        ):
            parts = [parts[0], f"{flow[1]}.parquet"]
        if not all(
            safe_file_part(part) or (i == 1 and _SANDBOX_DIRECTORY.fullmatch(part))
            for i, part in enumerate(parts)
        ):
            return False
    return True


_CNT_SFX = ("_count", "_n", "_events", "_records")


def _is_count(key: str) -> bool:
    return key in _COUNTS or key.startswith("n_") or key.endswith(_CNT_SFX)


def _raw_counts(d: dict, sib=False, pc=None) -> dict[str, int]:
    out = dict(pc or {})
    for k, v in d.items():
        nk = _normalize(k) if isinstance(k, str) else ""
        if type(v) is int and _is_count(nk):
            out[nk] = max(out.get(nk, v), v)
        elif sib and isinstance(v, dict) and set(nk.split("_")) & set(_S.split()):
            out = _raw_counts(v, True, out)
    return out


def _count(value: Any, minimum: int | tuple[int, int], step: int) -> int | str | None:
    floor, source = minimum if isinstance(minimum, tuple) else (minimum, 0)
    if value is None or value == f"<{source or floor}" or 0 < source < floor:
        return None if value is None else f"<{max(floor, source)}"
    if type(value) is not int or value < 0:
        raise ValueError("invalid_count")
    if value < floor and (source != floor or value != _count(floor, floor, step)):
        return f"<{floor}"
    return (value * 2 + step) // (step * 2) * step


def _number(value: Any) -> bool:
    return (type(value) is int and value.bit_length() < 100) or (
        type(value) is float and math.isfinite(value)
    )


def _aggregate_record(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    names = {_normalize(key) for key in value if isinstance(key, str)}
    return bool(names & _DENOMINATORS) or (
        {"name", "dtype"} <= names <= _LABELS | _COUNTS | {"n_non_missing", "n_missing"}
        and isinstance(value.get("name"), str)
        and isinstance(value.get("dtype"), str)
    )


def _suppress_complementary(raw, proj, minimum: int, pc=None, pre=True, mc=1):
    tag, flg, n, pm = f"<{minimum}", set(), _normalize, pc or {}
    cols = list({k for r in proj for k in r if _is_count(n(k))})
    hi = set()
    for i, r in enumerate(proj):
        for k in cols:
            v, rv = r.get(k), raw[i].get(k)
            if v == "suppressed" or (v == tag and (rv > 0 if type(rv) is int else pre)):
                hi.add((i, k))
    if not hi or sum(any(_is_count(n(k)) for k in r) for r in proj) < mc:
        return proj
    pden = max(pm.values(), default=None)
    rs, chg = range(len(proj)), True
    ax = [([(i, k) for i in rs], n(k)) for k in cols]
    ax += [([(i, k) for k in cols], "") for i in rs]
    while chg:
        chg = False
        for cells, ck in ax:
            if not any(c in hi for c in cells):
                continue
            vis = [(i, k, raw[i][k]) for i, k in cells if type(proj[i].get(k)) is int]
            pt = pm.get(ck, pden) if ck else None
            vals = [v for _, _, v in vis] + ([] if pt is None else [pt])
            top = max(vals) if len(vals) > 1 else None
            low = sorted((v, i, k) for i, k, v in vis if top not in (None, v))
            if low and sum(c in hi for c in cells) < 2:  # one complement: smallest
                _, i, k = low[0]
                proj[i][k], chg = "suppressed", True
                hi.add((i, k))
                flg.add(i)
    for i in flg:
        for k in tuple(proj[i]):
            if not (_is_count(n(k)) or n(k) in _LABELS):
                del proj[i][k]
    return proj


def _strata_records(raw, projected, path=()):
    if path and not {"columns", "rows"} <= projected.keys():
        yield path[1:], raw, projected
    children = sum(isinstance(item, dict) for item in projected.values())
    if path and (_raw_counts(raw) or {"columns", "rows"} <= projected.keys()):
        return
    for key, item in projected.items():
        if isinstance(item, dict) and isinstance(raw.get(key), dict):
            leaf = not any(isinstance(v, dict) for v in item.values())
            if len(path) == children == 1 and leaf and "rows" not in item:
                yield None, raw[key], item
            yield from _strata_records(raw[key], item, (*path, key))


def _project_rows(columns, rows, minimum: int, step: int, depth: int, pc=None):
    if any(_time_key(c) or _time_val(c) for c in columns):
        raise ValueError("timestamp_blocked")
    if any(_secret_key(c) or _secret_text(c) for c in columns):
        raise ValueError("secret_blocked")
    raw_rows, proj = [], []
    row_pc = pc if len(rows) == 1 else None
    for row in rows:
        metrics = dict(zip(columns, row, strict=True))
        if len(metrics) != len(columns) or any(
            isinstance(c, (dict, list)) for c in row
        ):
            raise ValueError("row_like")
        raw_rows.append(metrics)
        proj.append(_project(metrics, minimum, step, depth=depth, pc=row_pc))
    proj = _suppress_complementary(raw_rows, proj, minimum, pc)
    if {"variable", "p_value", "test_name"} <= set(columns):
        masked = {r["variable"] for r, p in zip(raw_rows, proj) if "test_name" not in p}
        for row in proj:
            if row.get("variable") in masked:
                row.update(p_value=None, test_name="not_reported_small_cell")
    return [[r.get(c) for c in columns] for r in proj], proj != raw_rows


def _table(value: dict, minimum: int, step: int, depth: int, pc=None) -> dict | None:
    columns, rows = value.get("columns"), value.get("rows")
    if not (
        isinstance(columns, list)
        and columns
        and all(isinstance(c, str) for c in columns)
        and len(set(columns)) == len(columns)
        and isinstance(rows, list)
        and all(isinstance(r, list) and len(r) == len(columns) for r in rows)
    ):
        return None
    rest = {key: item for key, item in value.items() if key not in ("columns", "rows")}
    merged = _raw_counts(rest, True, pc) or None
    projected_rows, _ = _project_rows(columns, rows, minimum, step, depth + 1, merged)
    base = _project(rest, minimum, step, depth=depth + 1, pc=pc)
    return {**base, "columns": columns, "rows": projected_rows}


def _version(name, version, key):
    if not isinstance(name, str):
        return False
    from easyicu.resources import registered_definition

    definition = registered_definition(name)
    expected = getattr(definition, "definition_version", (None, ...)[key.endswith("s")])
    if isinstance(expected, str) and expected.isdigit():
        expected = int(expected)
    return type(version) is type(expected) and version == expected


class _CifGrid(dict):
    def __init__(self, unit, grid=()):
        super().__init__(grid)
        self.unit = unit

    def on_lattice(self, t):
        gap = _CIF_GAPS.get(self.unit, 0)
        return bool(gap and _number(t) and 0 < t < 10**5 and t % gap == 0)

    def supported_times(self, times, d, e, groups, ctx, require_cells):
        gap = _CIF_GAPS[self.unit]
        end = min(max(times), d.max()) if not d.empty else 0
        published = [0]
        for t in range(gap, int(end) + 1, gap):
            risk = groups[d.ge(t)].value_counts()
            eligible = d.le(t) & (d.gt(published[-1]) | e.eq(0))
            counts = e[eligible].groupby(groups).value_counts()
            cells = [*risk, *counts] if len(risk) == 2 and len(counts) == 6 else [0]
            with suppress(ValueError):
                require_cells(ctx, *cells)
                published.append(t)
        return [t for t in times if t in published]


class _ClockSchema(str):
    """Name of a builder projection that carries clock descriptors."""


def _project(value: Any, minimum: int, step: int, *, name="", depth=0, pc=None, p=True):
    if depth > 12:
        raise ValueError("row_like")
    if _time_val(value, name):
        raise ValueError("timestamp_blocked")
    if name == b"extension_catalog":
        for leaf in metadata_text(value):
            text = str(leaf)
            if _time_val(leaf) or _secret_text(text) or _time_val(text) or "traceback" in text.lower():
                raise ValueError("unsafe_text")
            numeric_text = isinstance(leaf, str) and _NUMERIC_FIELDS.fullmatch(text)  # typed numbers stay allowed
            word = re.fullmatch(r"(?!.*[a-fA-F]{20})(?:[A-Z][a-z]{1,15}){2,4}", text)  # letters-only names (enum class names) are not blobs
            if numeric_text or _ID_TOKEN.search(text) or _INLINE_COUNT.search(text) or _blob(text) and not word or len(text) > 2000:
                raise ValueError("unsafe_text")
            if any(ord(c) < 32 and c not in "\n\r\t" or ord(c) == 127 for c in text):
                raise ValueError("unsafe_text")
        return value
    if (
        isinstance(value, dict)
        and (t := _table(value, minimum, step, depth, pc)) is not None
    ):
        return t
    if isinstance(value, dict):
        result, counts, raw_c, identity = {}, {}, {}, {}
        zero_counts = name == "registered_exact_zero_counts"
        previous = 0
        builder = depth == 0 and {"definitions", "columns", "cohort_flow", "path"} <= value.keys()
        c = _raw_counts(value, True, pc) or None
        for key, item in value.items():
            if isinstance(key, str) and (_secret_key(key) or _secret_text(key)):
                raise ValueError("secret_blocked")
            if type(value) is _CifGrid:
                t = item.get("time") if isinstance(item, dict) else None
                if not value.on_lattice(t) or t <= previous or "estimate" not in item:
                    raise ValueError("timestamp_blocked")
                previous = t
                result[key] = _project(item, minimum, step, depth=depth + 1, pc=c, p=p)
                continue
            if not zero_counts and isinstance(key, str) and _artifact_id(key, item):
                result[key] = item
                continue
            if isinstance(key, str) and (_time_key(key) or _time_val(key)):
                from .target_trial_binding import is_clock_descriptor

                if not isinstance(name, _ClockSchema) or not is_clock_descriptor(name, key, item):
                    raise ValueError("timestamp_blocked")
            if not isinstance(key, str) or _identifier(key) or _unsafe_text(key):
                raise ValueError("identifier_key")
            if (
                depth == 0
                and key == "absence_semantics"
                and (
                    not isinstance(item, dict)
                    or any(
                        kind not in get_args(AbsenceSemantics) for kind in item.values()
                    )
                )
            ):
                raise ValueError("unsafe_text")
            normalized = _normalize(key)
            if builder and key == "definitions":
                if (
                    not isinstance(item, list)
                    or not item
                    or not all(map(is_definition_record, item))
                ):
                    raise ValueError("row_like")
                result[key] = [_project(r, minimum, step, depth=depth + 1, p=False) for r in item]
            elif builder and (
                (key == "n_patients" and item == NO_PATIENT_COUNT)
                or (key == "analysis_unit" and item in ("icu_stay", "row"))
                or (key == "patient_identity_available" and type(item) is bool)
            ):
                identity[key] = item
            elif builder and key == "population_context":
                from easyicu.research_agent.icu_rules import declared_ordinal_levels

                if (context := population_context_from_build(value)) is None:
                    raise ValueError("invalid_population_context")
                pop = context["population"]
                rules = {f"rule_{i}": row for i, row in enumerate(pop["criteria"])}
                variables = {}
                for column, descriptor in context["variables"].items():
                    metadata = dict(descriptor)
                    levels = metadata.pop("ordinal_levels", None)
                    if levels is not None and (
                        not 0 < len(levels) <= 25
                        or levels != sorted(set(levels))
                        or tuple(levels) != declared_ordinal_levels(column)
                    ):
                        raise ValueError("row_like")
                    variables[column] = metadata
                projected = _project(
                    context
                    | {"population": pop | {"criteria": rules}, "variables": variables},
                    minimum,
                    step,
                    name="population_context",
                )
                for row, cells in zip(
                    pop["criteria"], projected["population"]["criteria"].values()
                ):
                    row.update(cells)
                if isinstance((size := projected["cohort_size"])["rounded_n"], str):
                    size.update(rounded_n=None, suppressed=True)
                context["cohort_size"] = size
                result[key] = context
            elif name == "population_context" and key == "cohort_size":
                result[key] = _project(
                    item, minimum, step, name=key, depth=depth + 1, pc=pc, p=p
                )
            elif zero_counts:
                result[key] = _project(_count(item, minimum, step), minimum, step)
            elif _is_count(normalized):
                counts[key] = _count(item, minimum, step)
                if type(item) is int:
                    raw_c[key] = item
            elif key in {"definition_version", "definition_versions"}:
                if (
                    key == "definition_versions"
                    and name == ":"
                    and value.get("definition_versions_parameter") == "ConceptColumn.definition_versions"
                ):
                    from easyicu.api.concepts import registered_definition_versions

                    expected = registered_definition_versions(value.get("key"), value.get("database"))
                    if not isinstance(item, dict) or not item or item != expected:
                        raise ValueError(None)
                    result[key] = _project(item, minimum, step, name=normalized, depth=depth + 1, pc=c, p=p)
                    continue
                refs = item if key.endswith("s") else {value.get("key", name[1:]): item}
                if name[:1] != ":" or not all(_version(*r, key) for r in refs.items()):
                    raise ValueError("timestamp_blocked" if _time_val(item) else None)
                result[key] = item
            else:
                if name.startswith(":") and isinstance(item, (dict, list)):
                    normalized = ":" + key
                cp = p and not (
                    builder and key in {"cohort_flow", "observation_semantics_audit"}
                )
                if (builder and key == "columns") or (
                    depth == 0 and name == "population_context" and key == "variables"
                ):
                    normalized = _ClockSchema(normalized)
                result[key] = _project(item, minimum, step, name=normalized, depth=depth + 1, pc=c, p=cp)
        records = {}
        for scope, raw, projected in _strata_records(value, result):
            records.setdefault(scope, []).append((raw, projected))
        if not depth or any(_raw_counts(raw) for raw, _ in records.get((), ())):
            records.pop(None, None)
        for peers in records.values():
            raw, projected = zip(*peers)
            _suppress_complementary(raw, projected, minimum, c, p, 2)
        tag = f"<{minimum}"
        if (any(isinstance(cell, str) for cell in counts.values())) or (tag in counts.values()):
            landmark_fields = _landmark_build_fields(result) if depth == 0 and "n_rows" in counts else ()
            patient_only = {
                key for key, cell in counts.items() if isinstance(cell, str)
            } == {"n_patients"}
            if builder:
                landmark_fields += (
                    "observation_semantics_audit",
                    "registered_exact_zero_counts",
                )
            result = {
                key: item
                for key, item in result.items()
                if (_normalize(key) in _LABELS and isinstance(item, str))
                or (depth == 0 and key == "absence_semantics")
                or (
                    builder and key in {"definitions", "columns", "cohort_flow", "path"}
                )
                or (builder and key == "population_context")
                or (
                    builder
                    and patient_only
                    and key == "advisories"
                    and type(counts.get("n_rows")) is int
                )
                or key in landmark_fields
            }
            vis = {k: raw_c[k] for k, v in counts.items() if isinstance(v, int)}
            nz = any(raw_c.get(k, int(p)) > 0 for k, v in counts.items() if v == tag)
            if nz and len(vis) + len(pc or ()) > 1:
                top = max((*vis.values(), *(pc or {}).values()))
                counts |= {k: "suppressed" for k, v in vis.items() if v != top}
        return {**result, **counts, **identity}
    if isinstance(value, list):
        if name == "ordinal_levels":
            raise ValueError("row_like")
        if name in _INTERVALS and len(value) == 2 and all(_number(i) for i in value):
            if any(_time_val(i) for i in value):
                raise ValueError("timestamp_blocked")
            return value
        tables = all(
            isinstance(item, dict)
            and _table(item, minimum, step, depth, pc) is not None
            for item in value
        )
        if not (
            all(isinstance(item, str) for item in value)
            or all(map(_aggregate_record, value))
            or tables
        ):
            raise ValueError("row_like")
        proj = [_project(i, minimum, step, depth=depth + 1, pc=pc, p=p) for i in value]
        if value and not tables and _aggregate_record(value[0]):
            return _suppress_complementary(value, proj, minimum, pc, p)
        return proj
    if isinstance(value, str) and not _unsafe_text(value):
        return value
    if value is None or type(value) is bool or _number(value):
        return value
    if isinstance(value, str) and _secret_text(value):
        raise ValueError("secret_blocked")
    raise ValueError("unsafe_text")


def _landmark_build_fields(data: dict) -> tuple[str, ...]:
    landmark, flow = data.get("landmark"), data.get("cohort_flow")
    if not (
        isinstance(landmark, dict)
        and landmark.keys()
        == {"hours", "time_origin", "time_columns", "icu_death_time_kind"}
        and _number(landmark["hours"])
        and landmark["hours"] > 0
        and landmark["time_origin"] == "icu_landmark"
        and landmark["icu_death_time_kind"]
        in (None, "recorded", "icu_discharge_proxy", "last_observation_proxy")
        and isinstance(landmark["time_columns"], dict)
        and all(unit in ("hours", "days") for unit in landmark["time_columns"].values())
        and isinstance(flow, dict)
        and "landmark" in flow
        and all(
            isinstance(counts, dict)
            and {"n"} <= counts.keys() <= {"n", "excluded", "n_unidentifiable"}
            for counts in flow.values()
        )
    ):
        return ()
    return "landmark", "cohort_flow"


def _blocked(
    code: str = "privacy_blocked", files: list[str] | None = None
) -> tuple[dict, GuardStatus]:
    return {
        "status": "error",
        "summary": "Tool output was blocked by the privacy guard.",
        "data": {},
        "files": files or [],
        "error_code": code,
    }, "blocked"


def _native_method_projection(data: dict, minimum: int, step: int) -> tuple[dict, bool]:
    estimates, tables = data["estimates"], data["tables"]
    if not isinstance(estimates, list) or not isinstance(tables, list):
        raise ValueError("row_like")
    rest = {k: v for k, v in data.items() if k not in {"estimates", "tables"}}
    top_raw = _raw_counts(rest, True) or None
    projected = _project(rest, minimum, step)
    projected["estimates"], projected["tables"] = [], []
    changed, ids, raw_e, proj_e = False, [], [], []
    for item in estimates:
        mid, eid = item.get("model_id", ""), item.get("id", "")
        if isinstance(eid, str) and _secret_text(eid):
            raise ValueError("secret_blocked")
        if not _artifact_id("model_id", mid) or not re.fullmatch(f"{re.escape(mid)}_[a-z][a-z0-9_]{{0,63}}", eid):
            raise ValueError("identifier_key")
        m = {k: v for k, v in item.items() if k not in {"id", "model_id"}}
        ids.append((eid, mid))
        raw_e.append(m)
        proj_e.append(_project(m, minimum, step, pc=top_raw))
    sup = _suppress_complementary(raw_e, proj_e, minimum, top_raw)
    for (eid, mid), m, safe in zip(ids, raw_e, sup):
        if safe != m and any(v in (f"<{minimum}", "suppressed") for v in safe.values()):
            safe.update(supported=False, unsupported_reason="small_cell")
        changed |= safe != m
        projected["estimates"].append({"id": eid, "model_id": mid, **safe})
    for table in tables:
        if _time_val(table.get("id")):
            raise ValueError("timestamp_blocked")
        if table.keys() != {"id", "title", "columns", "rows"} or not safe_file_part(
            table["id"]
        ):
            raise ValueError("identifier_key")
        cols = table["columns"]
        meta = _project({"title": table["title"], "columns": cols}, minimum, step)
        rows, rchg = _project_rows(cols, table["rows"], minimum, step, 0, top_raw)
        changed |= rchg
        projected["tables"].append({"id": table["id"], **meta, "rows": rows})
    return projected, changed


def guard_output(
    payload: dict[str, Any], ctx: ToolContext, *, cif_grid: dict | str | bool = False
) -> tuple[dict[str, Any], GuardStatus]:
    minimum, step = ctx.config.min_cell, ctx.config.round_to
    if type(minimum) is not int or minimum < 10 or step < 1:
        return _blocked()
    if not isinstance(payload, dict):
        return _blocked()
    data = payload.get("data", {})
    files = payload.get("files", [])
    status = payload.get("status", "error")
    if (
        status not in ("ok", "error")
        or not isinstance(data, dict)
        or not _safe_files(files)
    ):
        return _blocked()
    code = payload.get("error_code")
    if status == "error" and isinstance(code, str) and code in _SANDBOX_BLOCKS:
        blocked, decision = _blocked(code, files)
        if code == "sandbox_artifact_blocked":
            reason = data.get("reason")
            artifact = data.get("artifact")
            blocked["data"] = {
                "reason": reason
                if isinstance(reason, str) and reason in _REASONS
                else "unsafe_artifact",
            }
            if isinstance(artifact, str) and re.fullmatch(r"(?:code|results|figures)/artifact-\d{1,3}", artifact):
                blocked["data"]["artifact"] = artifact
        return blocked, decision
    if status == "error" and code == "sandbox_output_rejected":
        blocked, decision = _blocked(code)
        reason = data.get("reason")
        blocked["data"] = {
            "reason": reason
            if isinstance(reason, str) and reason in _SANDBOX_REJECTIONS
            else "invalid_aggregate_shape",
        }
        return blocked, decision
    try:
        if {"definitions", "columns", "cohort_flow", "path"} <= data.keys():
            step = math.lcm(10, step)
            stamp = (data.get("population_context") or {}).get("generation", "")
            if (source := stamp.partition("/")[0]).isascii() and source.isdecimal():
                minimum = (minimum, int(source))
        if cif_grid and status == "ok" and "cif" in data:
            cif = data["cif"]
            if not isinstance(cif, dict) or not all(
                isinstance(grid, dict) for grid in cif.values()
            ):
                raise ValueError("row_like")
            if any(
                not isinstance(key, str)
                or not re.fullmatch(r"time_[1-9][0-9]{0,4}", key)
                for grid in cif.values()
                for key in grid
            ):
                raise ValueError("timestamp_blocked")
            if type(cif_grid) is not _CifGrid or cif != cif_grid:
                raise ValueError("timestamp_blocked")
            grids = {k: _CifGrid(cif_grid.unit, g) for k, g in cif.items()}
            data = {**data, "cif": grids}
        if {"estimates", "tables"} <= data.keys():
            projected, redacted = _native_method_projection(data, minimum, step)
        else:
            projected = _project(data, minimum, step, name=payload.get(b"pi", ""))
            redacted = projected != data
    except (ValueError, RecursionError, TypeError, AttributeError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else ""
        if reason in {"timestamp_blocked", "secret_blocked"}:
            return _blocked(reason)
        return _blocked()

    summary = payload.get("summary", "")
    if (
        not isinstance(summary, str)
        or _unsafe_text(summary)
        or re.search(r"\d", summary)
        or (redacted and status == "ok")
    ):
        summary = (
            "Tool results were privacy-filtered."
            if status == "ok"
            else "Tool execution failed."
        )
        redacted = True
    output = {"status": status, "summary": summary, "data": projected, "files": files}
    if status == "error" and isinstance(code, str) and _ERROR_CODE.fullmatch(code) and not _unsafe_text(code):
        output["error_code"] = code
    elif status == "error" and "error_code" in payload:
        redacted = True
    return output, "redacted" if redacted else "passed"


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non_finite_number")


def parse_sandbox_streams(stdout: bytes, stderr: bytes) -> dict[str, Any]:
    """Accept only C180-style aggregate JSON from an untrusted subprocess.

    Keep counts intact here so the registry can apply the configured thresholds
    once to the complete tool result. Never return either stream verbatim.
    """
    if stderr:
        raise ValueError("unsafe_stream")
    if not stdout.strip():
        return {}
    try:
        body = json.loads(
            stdout.decode("utf-8"),
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid_aggregate_shape") from exc
    if (
        not isinstance(body, dict)
        or body.keys() != {"aggregates"}
        or not isinstance(body["aggregates"], dict)
    ):
        raise ValueError("invalid_aggregate_shape")
    for label, group in body["aggregates"].items():
        if not _LABEL.fullmatch(label) or _identifier(label) or _blob(label):
            raise ValueError("invalid_aggregate_label")
        if not isinstance(group, dict) or not {"n"} <= group.keys() <= _COUNTS | _STATS:
            raise ValueError("invalid_aggregate_shape")
        for key, value in group.items():
            if key in _COUNTS:
                if type(value) is not int or not 0 <= value <= 10**9:
                    raise ValueError("invalid_count")
            elif value is not None and (not _number(value) or abs(value) > 10**12):
                raise ValueError("invalid_statistic")
    return body


def log_guard(
    ctx: ToolContext, tool: str, status: GuardStatus, detail: Any = None
) -> None:
    if isinstance(detail, dict):
        detail = detail.get("reasons")
    if isinstance(detail, str):
        detail = [detail]
    reasons = (
        sorted(
            {
                reason
                for reason in detail
                if isinstance(reason, str) and reason in _REASONS
            }
        )
        if isinstance(detail, (list, tuple))
        else []
    )
    if not reasons and status != "passed":
        reasons = ["output_blocked" if status == "blocked" else "output_redacted"]
    record = {
        "ts": time.time(),
        "run_id": ctx.run_id,
        "tool": tool,
        "status": status,
        "reasons": reasons,
    }
    ctx.guard_log.parent.mkdir(parents=True, exist_ok=True)
    with ctx.guard_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def scan_text_lines(lines: Iterable[str], *, min_cell: int = 10) -> list[str]:
    if min_cell < 1:
        return ["unsafe_artifact"]
    hits: set[str] = set()
    for line in lines:
        if not isinstance(line, str):
            return ["unsafe_artifact"]
        for k in re.findall(r"[\w.-]+(?=\s*[:=,;|])", line):
            if _time_key(k) or _identifier(k):
                hits.add("timestamp_blocked" if _time_key(k) else "identifier_key")
        if _TIME_VAL.search(line):
            hits.add("timestamp_blocked")
        if any(0 < int(m[1] or m[2]) < min_cell for m in _SMALL_TEXT.finditer(line)):
            hits.add("small_cell")
        if _ID_TOKEN.search(_SMALL_TEXT.sub("", line)) or _blob(line):
            hits.add("identifier_key")
    return sorted(hits)


def publication_hits(lines: Iterable[str], *, min_cell: int = 10) -> list[str]:
    """Scan published text: normalize quoted, Markdown and signed counts; an explicit zero count is a small cell."""
    lines = [re.sub(r"([:=]\s*)\+(?=\d)", r"\1", re.sub(r"[\"'`*]", "", s)) for s in lines if isinstance(s, str)]
    hits = set(scan_text_lines(lines, min_cell=min_cell))
    if any(_zero_count(s, m) for s in lines for m in _SMALL_TEXT.finditer(s)):
        hits.add("small_cell")
    return sorted(hits)


def _zero_count(line: str, m: re.Match) -> bool:
    key, after = re.match(r"\w*", m[0])[0].lower(), line[m.end():]
    if int(m[1] or m[2]) or re.match(r"\.\d*[1-9]", after):
        return False
    absent = re.search(r"(?:^|_)(?:missing|excluded)$", key) and not re.search(r"no[nt]_?missing$", key)
    return not (absent or m[2] is not None and re.match(r"\s+(?:missing|excluded)\b", after, re.I))


def _decoded(value: str) -> str:
    for _ in range(6):
        if (nxt := html.unescape(unquote(value))) == value:
            return value
        value = nxt
    raise ValueError


def _png_text(raw: bytes, xs: list[str]) -> list[str]:
    p, out, b2i = 8, [], int.from_bytes
    shapes = rb"IHDR.{10}\0\0[\0\1]|pHYs.{8}[\0\1]|cHRM.{32}|gAMA(?!\0{4}).{4}|sRGB[\0-\3]|IEND|(?:PLTE|IDAT|tRNS|tEXt|zTXt|iTXt|eXIf).*"
    forbidden, color = set(), {b"cHRM", b"gAMA", b"sRGB"}
    early = color | {b"PLTE", b"tRNS", b"pHYs"}
    transparency_size = {0: 2, 2: 6}.get(raw[25])  # IHDR colour type
    while p + 12 <= len(raw):
        end = p + 8 + b2i(raw[p : p + 4], "big")
        ck, crc = raw[p + 4 : p + 8], b2i(raw[end : end + 4], "big")
        if ck in forbidden or (ck == b"IHDR") != (p == 8):
            raise ValueError
        if end + 4 > len(raw) or zlib.crc32(raw[p + 4 : end]) != crc:
            raise ValueError
        body, p = raw[p + 8 : end], end + 4
        if not re.fullmatch(shapes, ck + body, re.S):
            raise ValueError
        if ck == b"tRNS" and transparency_size not in (None, len(body)):
            raise ValueError
        forbidden.update({b"IDAT": early, b"PLTE": color}.get(ck, ()), early & {ck})
        if ck in (b"tEXt", b"zTXt", b"iTXt"):
            k, sep, r = body.partition(b"\x00")
            ix, z = ck == b"iTXt", ck == b"zTXt"
            if not sep or (ck != b"tEXt" and r[ix] != 0) or (ix and r[0] > 1):
                raise ValueError
            la, tk, d = r[2:].split(b"\x00", 2) if ix else (b"", b"", r[z:])
            t = zlib.decompress(d) if z or (ix and r[0]) else d
            dec = t.decode("utf-8" if ix else "latin1", "replace")
            if k == b"XML:com.adobe.xmp":
                out += _svg_lines(dec, svg=False)
            ks = [k.decode("latin1")] + ([tk.decode("utf-8", "replace")] if tk else [])
            out += [la.decode("utf-8", "replace"), *(f"{x}: {dec}" for x in ks)]
        elif ck == b"eXIf":
            forbidden.add(ck)
            rows = map(_NUMERIC_FIELDS.fullmatch, "\n".join(xs).splitlines())
            invalid = not xs or any(_FIGURE_METADATA_REJECT.search(_decoded(s)) for s in xs)
            if sum(map(bool, rows)) > 1 or invalid or any("\0" in s for s in xs):
                raise ValueError
            out += [re.sub(r"(?<!\d)(\d{4}):(\d\d):(\d\d)", r"\1-\2-\3", s) for s in xs]
        elif ck == b"IEND":
            if p == len(raw):
                return out
            break
    raise ValueError


def _nt(e, d):
    k = e.tag in d and not e and _DC_RE.fullmatch((e.text or "").strip())
    return ("" if k else e.text or "") + "".join(_nt(c, d) + (c.tail or "") for c in e)


_MPL_ID = r"(?:[mph]|image|C[0-9a-f]{1,4}_[0-9a-f]{1,4}_)(?![0-9]{10})[0-9a-f]{10}"  # matplotlib hex ids
_SVG_REFS = re.compile(rf"#(?:{_MPL_ID}|[0-9a-fA-F]{{3,8}})\b")  # ids and colours
_XMP_PACKET = (
    r"""\A\ufeff?\s*<\?xpacket begin=(["'])\ufeff?\1 id=(["'])W5M0MpCehiHzreSzNTczkc9d\2\?>"""
    r"""(?P<body>.*)<\?xpacket end=(["'])[rw]\4\?>\s*\Z"""
)
_SVG_DOCTYPE = '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">'
_SVG_NS = {"http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink", "http://purl.org/dc/elements/1.1/",
           "http://creativecommons.org/ns#", "http://www.w3.org/1999/02/22-rdf-syntax-ns#"}


def _png_lines(raw: bytes) -> list[str]:
    if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[-8:] != b"IEND\xaeB`\x82":
        raise ValueError
    from PIL import Image

    with Image.open(BytesIO(raw)) as im:
        im.load()
        tiff = im.info.get("exif", b"")[6:].removeprefix(b"Exif\0\0")
        texts = []
        if "exif" in im.info:
            order = {b"II*\0": "<", b"MM\0*": ">"}[tiff[:4]]
            offset = unpack_from(order + "I", tiff, 4)[0]
            if not 8 <= offset <= len(tiff) - 6:
                raise ValueError
            count = unpack_from(order + "H", tiff, offset)[0]
            end = offset + 2 + 12 * count
            if unpack_from(order + "I", tiff, end)[0]:
                raise ValueError
            types = {270: (2,), 37510: (1, 7)}
            for position in range(offset + 2, end, 12):
                tag, kind, size, start = unpack_from(order + "HHII", tiff, position)
                if not size or kind not in types.get(tag, (1,)):
                    raise ValueError
                in_chunk = 8 <= start <= len(tiff) - size
                overlaps = start < end + 4 and start + size > offset
                if size > 4 and (not in_chunk or overlaps):
                    raise ValueError
            exif = im.getexif()
            if len(exif) != count or exif.keys() - {270, 37510, *range(40091, 40096)}:
                raise ValueError
            for tag, value in exif.items():
                codec = "utf-16-le"
                if tag == 270:
                    value, codec = value.encode("latin1"), "ascii"
                elif tag == 37510:
                    prefix, value = value[:8], value[8:]
                    be = order == ">" and (any(value[1::2]) or not value[::2].isascii())
                    bom = value[:2] in (b"\xff\xfe", b"\xfe\xff")
                    wide = "utf-16" if bom else ("utf-16-be" if be else "utf-16-le")
                    codec = {b"ASCII\0\0\0": "ascii", b"UNICODE\0": wide}[prefix]
                texts.append(value.decode(codec).rstrip("\0"))
    return _png_text(raw, texts)


def _svg_lines(txt: str, *, svg: bool = True) -> list[str]:
    decl = [" ".join(d.split()) for d in re.findall(r"<!(?!--|\[CDATA\[)[^>]*>", txt)]
    ns = [u for _, (_, u) in ET.iterparse(BytesIO(txt.encode()), events=("start-ns",))]
    body = txt if svg else re.sub(_XMP_PACKET, r"\g<body>", txt, flags=re.S)
    if decl not in ([], [_SVG_DOCTYPE] * svg) or re.search(r"<\?(?!xml\s)", body):
        raise ValueError  # declarations, instructions and namespace URIs are not scanned content
    if len(re.findall(r"<\?xml\s", txt, re.I)) > 1:
        raise ValueError
    root = ET.fromstring(txt)
    out = ["xmlns=" + re.sub(r"[\"']", " ", _decoded(u)) for u in ns if u not in _SVG_NS]
    if svg and root.tag.rsplit("}", 1)[-1].lower() != "svg":
        raise ValueError
    jts = ("text", "title", "desc", "foreignobject", "metadata")
    meta_tags = ("metadata", "{http://www.w3.org/2000/svg}metadata")
    out += [*map(html.unescape, re.findall(r"<!--(.*?)-->", txt, re.S))]
    metadata = set()
    for el in root.iter():
        tg, tx = el.tag.rsplit("}", 1)[-1].lower(), (el.text or "").strip()
        fields = (tx, (el.tail or "").strip(), *el.attrib.values()) if not svg else ()
        if any(map(_FIGURE_METADATA_REJECT.search, map(_decoded, fields))):
            raise ValueError
        css = "".join(el.itertext()) if svg and tg == "style" else ""
        css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        if not re.fullmatch(r"[\w\s*{}:;#.,%>-]*", css):
            raise ValueError  # CSS url()/data:/@import/quotes/escapes
        if svg and el.tag in meta_tags and el not in metadata:
            metadata.update(el.iter())
        dc = (el.tag == _DC_D if svg else el.tag in _XMP_DT) and not el
        jt = tg in jts or (not svg or el in metadata) and not dc
        dt = _XMP_DT if not svg else ({_DC_D} if el in metadata else ())
        t = _nt(el, dt) if jt else (f"date={tx}" if dc and tx else el.text)
        if (not svg or el in metadata) and not dc and t and t.strip():
            t = f"{_normalize(el.tag.rsplit('}', 1)[-1])}={t.strip()}"
        if dc and el.tag in dt and _DC_RE.fullmatch(tx):
            t = ""
        out.extend(s for s in (t, el.tail) if s)
        for ak, av in el.attrib.items():
            an, al, av = (x := ak.rsplit("}", 1)[-1]), x.lower(), _decoded(av)
            if not svg or el in metadata:
                if not av or (ak in _XMP_DT and _DC_RE.fullmatch(av.strip())):
                    continue
                v = f"date={av}" if ak in _XMP_DT else f"{_normalize(an)}={av}"
            elif re.search(r"data:", av, re.I):
                if not (al == "href" and av.startswith("data:image/png;base64,")):
                    raise ValueError
                out += _png_lines(base64.b64decode(re.sub(r"\s", "", av[22:]), validate=True))
                continue
            elif al in ("id", "class", "title", "desc", "href") or al[:5] in ("data-", "aria-"):
                if al in ("id", "href") and re.fullmatch(f"#?{_MPL_ID}", av):
                    continue
                if al == "id" and re.fullmatch(r"[A-Z][A-Za-z]{2,40}_\d{1,5}", av):
                    av = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", av)  # mpl group ids
                v = f"{_normalize(an[5:])}={av}" if al[:5] == "data-" else av
            else:  # presentation attributes too: name=value, minus matplotlib's random clip/marker refs
                v = f"{_normalize(an)}={_SVG_REFS.sub('#ref', av)}"
            out.append(v.removeprefix("resource=http://purl.org/dc/dcmitype/"))
            if _identifier(av) or _time_key(av):
                out.append(f"{_normalize(av)}=1")
    return out


def _pdf_lines(doc: Any, clip: Any) -> list[str]:
    if doc.embfile_count() or doc.get_ocgs() or doc.version_count != 1:
        raise ValueError
    xrefs = range(1, doc.xref_length())
    contents, probes = {}, []
    for page in doc:
        refs = sorted(page.get_contents())
        if not all(map(doc.xref_is_stream, refs)):
            raise ValueError
        contents[page.xref] = refs
        kind, value = doc.xref_get_key(page.xref, "Contents")
        if kind == "xref" and (owner := int(value.split()[0])) not in refs:
            contents[owner], contents[page.xref] = refs, [owner]
        probes.extend((x, doc.xref_get_key(page.xref, "Resources")[1]) for x in refs)
    page_streams = set().union(*contents.values())
    allowed = {doc.xref_xml_metadata(), *page_streams}
    ref, literal = r"(\d+) \d+ R\b", r"\((?:\\.|[^\\()])*\)"
    owners = {f[0]: "/Font" for page in doc for f in page.get_fonts()}
    for font in tuple(owners):
        kind, kids = doc.xref_get_key(font, "DescendantFonts")
        for xref in (font, *map(int, re.findall(ref, kids if kind == "array" else ""))):
            owners[xref] = "/Font"
            kind, descriptor = doc.xref_get_key(xref, "FontDescriptor")
            if kind == "xref":
                owners[int(descriptor.split()[0])] = "/FontDescriptor"
    owners.update({a[0]: "/Annot" for page in doc for a in page.annot_xrefs()})
    for page in doc:
        allowed.update(x for image in page.get_images() for x in image[:2])
        for key in ("Pattern", "Shading"):
            kind, value = doc.xref_get_key(page.xref, f"Resources/{key}")
            if kind == "xref":
                value = doc.xref_object(int(value.split()[0]), compressed=True)
            value = re.sub(literal, "", value)
            for asset in map(int, re.findall(ref, value)):
                if doc.xref_get_key(asset, f"{key}Type")[0] == "int":
                    allowed.add(asset)
    blocked = r"/(?:EmbeddedFiles|EmbeddedFile|FileAttachment|EF|AF|JavaScript|XFA|RichMedia(?:Execute)?)(?![\w#.-])"
    resources = r"/(?:FontFile[23]?|CIDToGIDMap|ToUnicode|AP<</N)\s+" + ref
    for xref in xrefs:
        obj = re.sub(literal, "", doc.xref_object(xref, compressed=True))
        refs = map(int, re.findall(ref, obj))
        if sorted(x for x in refs if x in page_streams) != contents.get(xref, []):
            raise ValueError
        if re.search(blocked, obj):
            raise ValueError
        if re.search(r"/Subtype/Form\b|/PatternType 1\b", obj):
            probes.append((xref, doc.xref_get_key(xref, "Resources")[1]))
        if owners.get(xref) != doc.xref_get_key(xref, "Type")[1]:
            continue
        kind, glyphs = doc.xref_get_key(xref, "CharProcs")
        if kind == "xref":
            glyphs = doc.xref_object(int(glyphs.split()[0]), compressed=True)
        glyph_refs = list(map(int, re.findall(ref, glyphs)))
        font_resources = doc.xref_get_key(xref, "Resources")[1]
        probes.extend((x, font_resources) for x in glyph_refs)
        allowed.update(glyph_refs, map(int, re.findall(resources, obj)))
    if any(doc.xref_is_stream(x) and x not in allowed for x in xrefs):
        raise ValueError
    lines, dk = [p.get_text("text") for p in doc], ("creationDate", "modDate")
    lines += [t for _, t, *_ in doc.get_toc() or () if type(t) is str]
    lines += [*doc.resolve_names()]  # named destinations
    its = [(k, v, True) for k, v in (doc.metadata or {}).items()]
    for p in doc:
        for link in p.get_links() or ():
            for key in ("uri", "file", "nameddest"):
                if isinstance(target := link.get(key), str) and target:
                    for _ in range(6):
                        lines += [target, unquote_plus(target)]
                        if (decoded := unquote(target)) == target:
                            break
                        target = decoded
                    else:
                        raise ValueError
        for a in p.annots() or ():
            lines.append(a.get_text("text"))
            its += [(k, v, k in dk) for k, v in (a.info or {}).items()]
    for k, v, pr in its:
        if type(v) is str and v and not (k in dk and _PDF_DT.fullmatch(v.strip())):
            lines.append(f"{k}: {v}" if pr else v)
    probe = doc.new_page()
    for xref, resources in probes:
        doc.xref_set_key(probe.xref, "Resources", resources)
        doc.xref_set_key(probe.xref, "Contents", f"{xref} 0 R")
        probe = doc.reload_page(probe)
        paints = []
        previous = -2
        for span in probe.get_texttrace():
            sequence = span["seqno"]
            if sequence > previous + 1:
                paints.append("\n")
            paints.extend(chr(char[0]) for char in span["chars"])
            previous = sequence
        drawn = "".join(paints)
        text = probe.get_text(clip=clip)
        matches = "".join(drawn.split()) == "".join(text.split())
        digits = re.findall(r"\d+", drawn) == re.findall(r"\d+", text)
        if re.search(r"[\ufffd\0]", drawn) or not matches or not digits:
            raise ValueError
        if any(_NUMERIC_FIELDS.fullmatch(view) for view in (text, drawn)):
            raise ValueError  # unlabelled numeric stream
        lines.extend((text, drawn))
    doc.delete_page(-1)
    return lines + (_svg_lines(x, svg=False) if (x := doc.get_xml_metadata()) else [])


def scan_figure_file(
    path: str | Path | None, *, min_cell: int = 10, payload: bytes | None = None
) -> list[str]:
    target = Path(path or "")
    ext = target.suffix.lower()
    if (
        min_cell < 1
        or ext not in (".svg", ".png", ".pdf")
        or (payload is None and not target.is_file())
    ):
        return ["unsafe_artifact"]
    try:
        raw = target.read_bytes() if payload is None else payload
        if not 0 < len(raw) <= 50 * 1024 * 1024:
            raise ValueError
        if ext == ".svg":
            lines = _svg_lines(raw.decode("utf-8"))
        elif ext == ".png":
            lines = _png_lines(raw)
        else:
            if not raw.startswith(b"%PDF-") or not raw.rstrip().endswith(b"%%EOF"):
                raise ValueError
            import pymupdf

            with pymupdf.open(stream=raw, filetype="pdf") as doc:
                attached = any(a.type[0] == pymupdf.PDF_ANNOT_FILE_ATTACHMENT for p in doc for a in p.annots() or ())
                acts = r"/(?:JavaScript|JS|OpenAction|AA|SubmitForm|ImportData|XFA)\b"
                scripted = any(re.search(acts, doc.xref_object(x)) for x in range(1, doc.xref_length()))
                if doc.is_repaired or doc.needs_pass or not len(doc) or doc.embfile_count() or attached or doc.get_ocgs() or scripted:
                    raise ValueError
                lines = _pdf_lines(doc, pymupdf.INFINITE_RECT())
                lines.extend(p.get_label() for p in doc if p.get_label())
    except Exception:
        return ["unsafe_artifact"]
    return publication_hits(lines, min_cell=min_cell)


def guard_figure_file(path, *, min_cell: int = 10) -> tuple[dict, GuardStatus]:
    rs = scan_figure_file(path, min_cell=min_cell)
    if not rs:
        return {"status": "ok", "reasons": [], "forward_action": None}, "passed"
    c = rs[0] if rs == ["timestamp_blocked"] else "sandbox_artifact_blocked"
    a = "Regenerate figure with counts >= min_cell and no IDs or dates."
    d = {"status": "error", "error_code": c, "reasons": rs, "forward_action": a}
    return d, "blocked"
