"""Project tool results onto the model-visible aggregate surface."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any, get_args

from easyicu.concept.export_metadata import AbsenceSemantics

from .builder_context import population_context_from_build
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
    "unsafe_stream", "unsafe_artifact", "output_blocked", "output_redacted",
})


def _normalize(key: str) -> str:
    key = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", key)
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()).strip("_")


def _identifier(key: str) -> bool:
    normalized = _normalize(key)
    return normalized == "id" or _IDENTIFIER.search(normalized) is not None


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


def _table(value: dict, minimum: int, step: int, depth: int) -> dict | None:
    """Project an aggregate table (string columns, rows of scalar cells) through the per-record rules."""
    columns, rows = value.get("columns"), value.get("rows")
    if not (isinstance(columns, list) and columns and all(isinstance(c, str) for c in columns)
            and len(set(columns)) == len(columns) and isinstance(rows, list)
            and all(isinstance(r, list) and len(r) == len(columns) for r in rows)):
        return None
    projected_rows = []
    for row in rows:
        if any(isinstance(cell, (dict, list)) for cell in row):
            raise ValueError("row_like")
        record = _project(dict(zip(columns, row)), minimum, step, depth=depth + 1)
        projected_rows.append([record.get(column) for column in columns])
    rest = {key: item for key, item in value.items() if key not in ("columns", "rows")}
    return {**_project(rest, minimum, step, depth=depth + 1), "columns": columns, "rows": projected_rows}


def _project(value: Any, minimum: int, step: int, *, name: str = "", depth: int = 0) -> Any:
    if depth > 12:
        raise ValueError("row_like")
    if isinstance(value, dict) and (table := _table(value, minimum, step, depth)) is not None:
        return table
    if isinstance(value, dict):
        result = {}
        counts = {}
        builder = depth == 0 and {"definitions", "columns", "cohort_flow", "path"} <= value.keys()
        for key, item in value.items():
            if isinstance(key, str) and _artifact_id(key, item):
                result[key] = item
                continue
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
            elif builder and key == "population_context":
                if (context := population_context_from_build(value)) is None:
                    raise ValueError("invalid_population_context")
                pop = context["population"]
                rules = {f"rule_{i}": row for i, row in enumerate(pop["criteria"])}
                projected = _project(context | {"population": pop | {"criteria": rules}}, minimum, step)
                for row, cells in zip(pop["criteria"], projected["population"]["criteria"].values()):
                    row.update(cells)
                if isinstance((size := projected["cohort_size"])["rounded_n"], str):
                    size.update(rounded_n=None, suppressed=True)
                context["cohort_size"] = size
                result[key] = context
            elif _is_count(normalized):
                counts[key] = _count(item, minimum, step)
            else:
                result[key] = _project(item, minimum, step, name=normalized, depth=depth + 1)
        if any(isinstance(cell, str) for cell in counts.values()):
            # Landmark definitions and already projected flow counts are safe at any cohort size.
            landmark_fields = _landmark_build_fields(result) if depth == 0 and "n_rows" in counts else ()
            result = {
                key: item for key, item in result.items()
                if (_normalize(key) in _LABELS and isinstance(item, str))
                or (depth == 0 and key == "absence_semantics")
                or (builder and key in {"definitions", "columns", "cohort_flow", "path"})
                or (builder and key == "population_context")
                or key in landmark_fields
            }
        return {**result, **counts}
    if isinstance(value, list):
        if name in _INTERVALS and len(value) == 2 and all(_number(item) for item in value):
            return value
        tables = all(isinstance(item, dict) and _table(item, minimum, step, depth) is not None for item in value)
        if not (all(isinstance(item, str) for item in value) or all(map(_aggregate_record, value)) or tables):
            raise ValueError("row_like")
        return [_project(item, minimum, step, depth=depth + 1) for item in value]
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
        rows = []
        for row in table["rows"]:
            metrics = dict(zip(columns, row, strict=True))
            if len(metrics) != len(columns) or any(isinstance(value, (dict, list)) for value in row):
                raise ValueError("row_like")
            safe = _project(metrics, minimum, step)
            changed |= safe != metrics
            rows.append([safe.get(column) for column in columns])
        projected["tables"].append({"id": table["id"], **metadata, "rows": rows})
    return projected, changed


def guard_output(payload: dict[str, Any], ctx: ToolContext) -> tuple[dict[str, Any], GuardStatus]:
    minimum, step = ctx.config.min_cell, ctx.config.round_to
    if type(minimum) is not int or minimum < 10 or step < 1:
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
            step = math.lcm(10, step)
            stamp = (data.get("population_context") or {}).get("generation", "")
            if (source := stamp.partition("/")[0]).isascii() and source.isdecimal():
                minimum = (minimum, int(source))
        if {"estimates", "tables"} <= data.keys():
            projected, redacted = _native_method_projection(data, minimum, step)
        else:
            projected = _project(data, minimum, step)
            redacted = projected != data
    except (ValueError, RecursionError, TypeError, AttributeError):
        return _blocked()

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
