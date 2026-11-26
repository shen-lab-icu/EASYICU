"""Project tool results onto the model-visible aggregate surface."""

from __future__ import annotations

import datetime as _dt
import html
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, get_args

from easyicu.concept.export_metadata import AbsenceSemantics

from .builder_definitions import is_definition_record
from .contracts import GuardStatus, ToolContext

_COUNTS = frozenset({
    "n", "count", "counts", "denominator", "numerator", "events", "excluded",
    "missing", "non_missing", "nonmissing", "sample_size", "total_n", "total_count",
})
_DENOMINATORS = frozenset({"n", "count", "denominator", "sample_size", "n_rows", "n_total"})
_LABELS = frozenset({"label", "group", "name", "step", "key", "term", "variable", "column", "dtype", "title"})
_STATS = frozenset({
    "mean", "median", "sd", "variance", "rate", "percent", "proportion", "estimate",
    "lower", "upper", "ci_low", "ci_high", "p_value", "q25", "q75", "iqr", "se",
    "odds_ratio", "risk_difference", "hazard_ratio",
})
_INTERVALS = frozenset({"ci", "confidence_interval", "bounds"})
_IDENTIFIER = re.compile(
    r"(?:^|_)(?:patient(?:_?unit_?stay|_?health_?system_?stay)?|subject|person|"
    r"hadm|icu_?stay|stay|admission|encounter|record|row|case)_?"
    r"(?:id|identifier|key|index|hash|number)(?:_|$)"
    r"|(?:^|_)(?:mrn|dob|ssn|uniquepid|pid|identifier|first_name|last_name|"
    r"patient_name|medical_record_number)(?:_|$)",
)
_HEX = re.compile(r"[\da-fA-F]{20,}")
_TIME_KEY = re.compile(r"(?:^|_)(?:(?:admit|disch(?:arge)?|in|out|chart|store|start|end|enter)_?time|deathtime|death_time$|(?:chart|birth|death)?_?date|date_?time|dttm|time_?stamp|dob|dod)(?:_|$)")
_TIME_VAL = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_SMALL_TEXT = re.compile(r"\b(?:n|count|events|excluded|cases|subjects|patients|stays)\s*[:=]\s*(\d+)\b|\b(\d+)\s+(?:patients?|subjects?|stays?|observations?|rows?|records?|events?|cases?)\b", re.I)
_ID_TOKEN = re.compile(r"(?<![\d.])\d{6,}(?!\d)")
_SVG_SKIP = re.compile(r"<style\b[^>]*>.*?</style>|<dc:date\b[^>]*>.*?</dc:date>", re.S | re.I)
# Ids of the tool's own artifacts (estimates, models, tables, figures). Their values are short labels that begin
# with a letter; a numeric, long or blob-like value stays a possible person identifier and is withheld.
_ARTIFACT_ID_KEYS = frozenset({
    "id", "model_id", "estimate_id", "table_id", "figure_id", "analysis_id", "term_id", "variant_id",
    "definition_id", "concept_id",
})
_ARTIFACT_ID_VALUE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}\Z")
_BASE64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
_WORD = r"(?:[A-Z]{2,6}|[A-Za-z][a-z]{1,30})"
_WORD_LIST = re.compile(rf"{_WORD}(?:/{_WORD})+")  # e.g. "IABP/LVAD/Impella", "warfarin/phenprocoumon"
_INLINE_COUNT = re.compile(
    r"\b(?:n|count|events|excluded)\s*[:=]\s*\d|"
    r"\b\d[\d,.]*\s+(?:patients?|subjects?|stays?|observations?|rows?|records?|events?)\b",
    re.I,
)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUMERIC_FIELDS = re.compile(rf"^\s*{_NUMBER}(?:[\s,;|]+{_NUMBER})*\s*$")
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
    "unsafe_stream", "unsafe_artifact", "output_blocked", "output_redacted", "timestamp_blocked",
})


def _normalize(key: str) -> str:
    key = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", key)
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()).strip("_")


def _identifier(key: str) -> bool:
    normalized = _normalize(key)
    return normalized == "id" or _IDENTIFIER.search(normalized) is not None


def _time_key(key: str) -> bool:
    return _TIME_KEY.search(_normalize(key)) is not None


def _time_val(v: Any) -> bool:
    return isinstance(v, _dt.date) or bool(isinstance(v, str) and _TIME_VAL.search(v))


def _artifact_id(key: str, value: Any) -> bool:
    return (
        _normalize(key) in _ARTIFACT_ID_KEYS and isinstance(value, str)
        and _ARTIFACT_ID_VALUE.fullmatch(value) is not None
        and not _blob(value) and re.search(r"\d{5,}", value) is None
    )


def _blob(value: str) -> bool:
    if _HEX.search(value):
        return True
    return any(
        len(token) >= 64 or any(char.isdigit() or char in "+/=" for char in token)
        or (any(char.islower() for char in token) and sum(char.isupper() for char in token) >= 4)
        for token in _BASE64.findall(value) if not _WORD_LIST.fullmatch(token)
    )


def _unsafe_text(value: str) -> bool:
    return (
        len(value) > 2000
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
        or "traceback" in value.lower()
        or _NUMERIC_FIELDS.fullmatch(value) is not None
        or _INLINE_COUNT.search(value) is not None
        or _blob(value)
        or any(_identifier(key) for key in re.findall(r"[\w.-]+(?=\s*[:=,;|])", value))
    )


def safe_text(value: str) -> bool:
    return not _unsafe_text(value)


def safe_file_part(part: str) -> bool:
    """Check an artifact path component before disclosing its name."""
    return bool(_FILE_PART.fullmatch(part)) and not (
        _identifier(part.split(".", 1)[0]) or _blob(part) or re.search(r"\d{5,}", part)
    )


def _safe_files(files: Any) -> bool:
    if not isinstance(files, list):
        return False
    for path in files:
        if not isinstance(path, str) or len(path) > 512:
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


def _is_count(key: str) -> bool:
    return key in _COUNTS or key.startswith("n_") or key.endswith(("_count", "_n"))


def _count(value: Any, minimum: int, step: int) -> int | str | None:
    if value is None or value == f"<{minimum}":
        return value
    if type(value) is not int or value < 0:
        raise ValueError("invalid_count")
    if value < minimum:
        return f"<{minimum}"
    return (value * 2 + step) // (step * 2) * step


def _number(value: Any) -> bool:
    return (type(value) is int and value.bit_length() < 100) or (type(value) is float and math.isfinite(value))


def _aggregate_record(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    names = {_normalize(key) for key in value if isinstance(key, str)}
    return bool(names & _DENOMINATORS) or (
        {"name", "dtype"} <= names <= _LABELS | _COUNTS | {"n_non_missing", "n_missing"}
        and isinstance(value.get("name"), str)
        and isinstance(value.get("dtype"), str)
    )


def _suppress_complementary(raw: list[dict], proj: list[dict], minimum: int) -> list[dict]:
    tag, flagged, n = f"<{minimum}", set(), _normalize
    for k in {k for r in proj for k in r if _is_count(n(k))}:
        nz = [raw[i].get(k) for i, r in enumerate(proj) if r.get(k) == tag]
        if not any(type(v) is int and v > 0 for v in nz):
            continue
        vis = [(i, raw[i][k]) for i, r in enumerate(proj) if isinstance(r.get(k), int)]
        if len(vis) > 1:
            top = max(v for _, v in vis)
            for i, v in vis:
                if v != top:
                    proj[i][k] = "suppressed"
                    flagged.add(i)
    for i in flagged:
        proj[i] = {k: v for k, v in proj[i].items() if _is_count(n(k)) or n(k) in _LABELS}
    return proj


def _project_rows(columns: list[str], rows: list[list], minimum: int, step: int, depth: int) -> tuple[list[list], bool]:
    if any(_time_key(c) for c in columns):
        raise ValueError("timestamp_blocked")
    raw_rows, proj = [], []
    for row in rows:
        metrics = dict(zip(columns, row, strict=True))
        if len(metrics) != len(columns) or any(isinstance(c, (dict, list)) for c in row):
            raise ValueError("row_like")
        raw_rows.append(metrics)
        proj.append(_project(metrics, minimum, step, depth=depth))
    proj = _suppress_complementary(raw_rows, proj, minimum)
    return [[r.get(c) for c in columns] for r in proj], any(p != r for p, r in zip(proj, raw_rows))


def _table(value: dict, minimum: int, step: int, depth: int) -> dict | None:
    """Project an explicit column/row aggregate table cell by cell."""
    columns, rows = value.get("columns"), value.get("rows")
    if not (
        isinstance(columns, list) and columns and all(isinstance(c, str) for c in columns)
        and len(set(columns)) == len(columns) and isinstance(rows, list)
        and all(isinstance(r, list) and len(r) == len(columns) for r in rows)
    ):
        return None
    projected_rows, _ = _project_rows(columns, rows, minimum, step, depth + 1)
    rest = {key: item for key, item in value.items() if key not in ("columns", "rows")}
    return {**_project(rest, minimum, step, depth=depth + 1), "columns": columns, "rows": projected_rows}


def _project(value: Any, minimum: int, step: int, *, name: str = "", depth: int = 0) -> Any:
    if depth > 12:
        raise ValueError("row_like")
    if _time_val(value):
        raise ValueError("timestamp_blocked")
    if isinstance(value, dict) and (table := _table(value, minimum, step, depth)) is not None:
        return table
    if isinstance(value, dict):
        result, counts, raw_c = {}, {}, {}
        builder = depth == 0 and {"definitions", "columns", "cohort_flow", "path"} <= value.keys()
        for key, item in value.items():
            if isinstance(key, str) and _artifact_id(key, item):
                result[key] = item
                continue
            if isinstance(key, str) and _time_key(key):
                raise ValueError("timestamp_blocked")
            if not isinstance(key, str) or _identifier(key) or _unsafe_text(key):
                raise ValueError("identifier_key")
            if depth == 0 and key == "absence_semantics" and (
                not isinstance(item, dict) or any(kind not in get_args(AbsenceSemantics) for kind in item.values())
            ):
                raise ValueError("unsafe_text")
            normalized = _normalize(key)
            if builder and key == "definitions":
                if not isinstance(item, list) or not item or not all(map(is_definition_record, item)):
                    raise ValueError("row_like")
                result[key] = [_project(row, minimum, step, depth=depth + 1) for row in item]
            elif _is_count(normalized):
                counts[key] = _count(item, minimum, step)
                if type(item) is int:
                    raw_c[key] = item
            else:
                result[key] = _project(item, minimum, step, name=normalized, depth=depth + 1)
        tag = f"<{minimum}"
        if tag in counts.values():
            landmark_fields = _landmark_build_fields(result) if depth == 0 and "n_rows" in counts else ()
            result = {
                key: item for key, item in result.items()
                if (_normalize(key) in _LABELS and isinstance(item, str))
                or (depth == 0 and key == "absence_semantics")
                or (builder and key in {"definitions", "columns", "cohort_flow", "path"})
                or key in landmark_fields
            }
            vis = {k: raw_c[k] for k, v in counts.items() if isinstance(v, int)}
            nz = any(raw_c.get(k, 0) > 0 for k, v in counts.items() if v == tag)
            if len(vis) > 1 and nz:
                top = max(vis.values())
                counts |= {k: "suppressed" for k, v in vis.items() if v != top}
        return {**result, **counts}
    if isinstance(value, list):
        if name in _INTERVALS and len(value) == 2 and all(_number(item) for item in value):
            return value
        tables = all(isinstance(item, dict) and _table(item, minimum, step, depth) is not None for item in value)
        if not (all(isinstance(item, str) for item in value) or all(map(_aggregate_record, value)) or tables):
            raise ValueError("row_like")
        proj = [_project(item, minimum, step, depth=depth + 1) for item in value]
        if value and not tables and _aggregate_record(value[0]):
            return _suppress_complementary(value, proj, minimum)
        return proj
    if isinstance(value, str) and not _unsafe_text(value):
        return value
    if value is None or type(value) is bool or _number(value):
        return value
    raise ValueError("unsafe_text")


def _landmark_build_fields(data: dict) -> tuple[str, ...]:
    landmark, flow = data.get("landmark"), data.get("cohort_flow")
    if not (
        isinstance(landmark, dict) and landmark.keys() == {"hours", "time_origin", "time_columns", "icu_death_time_kind"}
        and _number(landmark["hours"]) and landmark["hours"] > 0 and landmark["time_origin"] == "icu_landmark"
        and landmark["icu_death_time_kind"] in (None, "recorded", "icu_discharge_proxy", "last_observation_proxy")
        and isinstance(landmark["time_columns"], dict)
        and all(unit in ("hours", "days") for unit in landmark["time_columns"].values())
        and isinstance(flow, dict) and "landmark" in flow
        and all(isinstance(counts, dict) and {"n"} <= counts.keys() <= {"n", "excluded", "n_unidentifiable"}
                for counts in flow.values())
    ):
        return ()
    return "landmark", "cohort_flow"


def _blocked(code: str = "privacy_blocked", files: list[str] | None = None) -> tuple[dict, GuardStatus]:
    return {
        "status": "error",
        "summary": "Tool output was blocked by the privacy guard.",
        "data": {},
        "files": files or [],
        "error_code": code,
    }, "blocked"


def _native_method_projection(data: dict, minimum: int, step: int) -> tuple[dict, bool]:
    """Guard typed method tables and estimates, retaining generated analysis coordinates."""
    estimates, tables = data["estimates"], data["tables"]
    if not isinstance(estimates, list) or not isinstance(tables, list):
        raise ValueError("row_like")
    projected = _project({k: v for k, v in data.items() if k not in {"estimates", "tables"}}, minimum, step)
    projected["estimates"], projected["tables"] = [], []
    changed = False
    for item in estimates:
        model_id = item.get("model_id", "")
        estimate_id = item.get("id", "")
        if (not _artifact_id("model_id", model_id)
                or not re.fullmatch(rf"{re.escape(model_id)}_[a-z][a-z0-9_]{{0,63}}", estimate_id)):
            raise ValueError("identifier_key")
        metrics = {key: value for key, value in item.items() if key not in {"id", "model_id"}}
        safe = _project(metrics, minimum, step)
        if safe != metrics and any(value == f"<{minimum}" for value in safe.values()):
            safe.update(supported=False, unsupported_reason="small_cell")
        changed |= safe != metrics
        projected["estimates"].append({"id": estimate_id, "model_id": model_id, **safe})
    for table in tables:
        if table.keys() != {"id", "title", "columns", "rows"} or not safe_file_part(table["id"]):
            raise ValueError("identifier_key")
        columns = table["columns"]
        metadata = _project({"title": table["title"], "columns": columns}, minimum, step)
        rows, row_changed = _project_rows(columns, table["rows"], minimum, step, 0)
        changed |= row_changed
        projected["tables"].append({"id": table["id"], **metadata, "rows": rows})
    return projected, changed


def guard_output(payload: dict[str, Any], ctx: ToolContext) -> tuple[dict[str, Any], GuardStatus]:
    minimum, step = ctx.config.min_cell, ctx.config.round_to
    if minimum < 1 or step < 1:
        return _blocked()
    data = payload.get("data", {})
    files = payload.get("files", [])
    status = payload.get("status", "error")
    if status not in ("ok", "error") or not isinstance(data, dict) or not _safe_files(files):
        return _blocked()
    code = payload.get("error_code")
    if status == "error" and isinstance(code, str) and code in _SANDBOX_BLOCKS:
        return _blocked(code, files)
    if status == "error" and code == "sandbox_output_rejected":
        blocked, decision = _blocked(code)
        reason = data.get("reason")
        blocked["data"] = {
            "reason": reason if isinstance(reason, str) and reason in _SANDBOX_REJECTIONS else "invalid_aggregate_shape",
        }
        return blocked, decision
    try:
        if {"definitions", "columns", "cohort_flow", "path"} <= data.keys():
            minimum, step = max(10, minimum), math.lcm(10, step)
        if {"estimates", "tables"} <= data.keys():
            projected, redacted = _native_method_projection(data, minimum, step)
        else:
            projected = _project(data, minimum, step)
            redacted = projected != data
    except (ValueError, RecursionError, TypeError, AttributeError) as exc:
        is_ts = str(exc) == "timestamp_blocked"
        return _blocked("timestamp_blocked" if is_ts else "privacy_blocked")

    summary = payload.get("summary", "")
    if (not isinstance(summary, str) or _unsafe_text(summary) or re.search(r"\d", summary)
            or (redacted and status == "ok")):
        summary = "Tool results were privacy-filtered." if status == "ok" else "Tool execution failed."
        redacted = True
    output = {"status": status, "summary": summary, "data": projected, "files": files}
    if status == "error" and isinstance(code, str) and _ERROR_CODE.fullmatch(code) and not _blob(code):
        output["error_code"] = code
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
            stdout.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid_aggregate_shape") from exc
    if not isinstance(body, dict) or body.keys() != {"aggregates"} or not isinstance(body["aggregates"], dict):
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


def log_guard(ctx: ToolContext, tool: str, status: GuardStatus, detail: Any = None) -> None:
    if isinstance(detail, dict):
        detail = detail.get("reasons")
    if isinstance(detail, str):
        detail = [detail]
    reasons = sorted({
        reason for reason in detail if isinstance(reason, str) and reason in _REASONS
    }) if isinstance(detail, (list, tuple)) else []
    if not reasons and status != "passed":
        reasons = ["output_blocked" if status == "blocked" else "output_redacted"]
    record = {"ts": time.time(), "run_id": ctx.run_id, "tool": tool, "status": status, "reasons": reasons}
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
        if _ID_TOKEN.search(line) or _blob(line):
            hits.add("identifier_key")
        if any(0 < int(m[1] or m[2]) < min_cell for m in _SMALL_TEXT.finditer(line)):
            hits.add("small_cell")
    return sorted(hits)


def scan_figure_file(path: str | Path, *, min_cell: int = 10) -> list[str]:
    target = Path(path)
    ext = target.suffix.lower()
    if min_cell < 1 or ext not in (".svg", ".png", ".pdf") or not target.is_file():
        return ["unsafe_artifact"]
    try:
        raw = target.read_bytes()
        if not 0 < len(raw) <= 50 * 1024 * 1024:
            raise ValueError
        if ext == ".svg":
            c = _SVG_SKIP.sub("", raw.decode("utf-8"))
            root = ET.fromstring(c)
            if root.tag.rsplit("}", 1)[-1].lower() != "svg":
                raise ValueError
            cm = re.findall(r"<!--(.*?)-->", c, re.S)
            lines = [*root.itertext(), *map(html.unescape, cm)]
        elif ext == ".png":
            if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[-8:] != b"IEND\xaeB`\x82":
                raise ValueError
            from PIL import Image

            with Image.open(target) as im:
                im.load()
                lines = [f"{k}: {v}" for k, v in im.info.items() if isinstance(v, str)]
        else:
            if not raw.startswith(b"%PDF-"):
                raise ValueError
            import pymupdf

            with pymupdf.open(target) as doc:
                lines = [p.get_text("text") for p in doc]
                md = doc.metadata or {}
                lines += [f"{k}: {v}" for k, v in md.items() if v and "Date" not in k]
    except Exception:
        return ["unsafe_artifact"]
    return scan_text_lines(lines, min_cell=min_cell)
