"""Fail-closed symlink and small-cell scanner for pi_engine exports."""

import json
import os
import re
import stat
from csv import Error as CSVError
from pathlib import Path

from . import guard, sandbox
from .tools_results import _open_artifact, _parse_bibtex

_MAX, _MSG = 32 * 1024**2, "Export refused by workspace privacy scan."
_MESSAGES = {"export_jpeg_unsupported": "Re-export the figure as PNG, SVG, or PDF."}
_TEXT, _FIGURES = {".bib", ".log", ".py"}, {".svg", ".png", ".pdf"}
_HOURS, _TYPED = {"start_hours", "end_hours"}, ("manuscript/", "receipts/", "results/")

_PMID = r"\bPMID:[ \t]*([0-9]{1,8})(?![\w-]|\.[0-9])"
_BIB_ID = re.compile(
    r"\b(?i:pmid)\s*=\s*\{([0-9]{1,8})(?=\})|"
    r"\b(?i:doi)\s*=\s*\{(10\.[0-9]{4,9}/[-\w./():;]+)(?=\})|"
    r"\b(?i:url)\s*=\s*\{(https://pubmed\.ncbi\.nlm\.nih\.gov/[0-9]{1,8}/?)(?=\})|"
    r"\b(?i:note)\s*=\s*\{" + _PMID
)
_RUN_TIMES = {"started", "ended", "started_at", "finished_at", "ended_at"}
_RECEIPT_LISTS = {
    "tools_called": "tool ts guard_status definitions path population_context absence_semantics analysis_unit n_rows n_patients patient_identity_available".split(),
    "deliverables": ("path", "sha256", "bytes"),
    "validator_findings": "severity code message fix_hint location finding_class".split(),
}


def _mask_citations(text, ext):
    if ext != ".bib":
        return re.sub(_PMID + r"|(?<=\]\()\.\./(?=figures/)", "", text)
    valid, entries = _parse_bibtex(text)
    allowed = []
    for _, _, data in entries:
        for key in data.keys() & {"doi", "pmid", "url", "note"}:
            allowed.extend(_BIB_ID.findall(f"{key}={{{data[key]}}}"))
    valid = valid and sorted(allowed) == sorted(_BIB_ID.findall(text))
    return _BIB_ID.sub("", text) if valid else text


def _named_rows(columns, rows):
    return [guard._unique_pairs(zip(columns, row, strict=True)) for row in rows]


def _json_table(data):
    match data:
        case [list(cols), *rows]:
            return _named_rows(cols, rows)
        case {"columns": list(cols), "index": list(index), "data": list(rows)}:
            if len(index) != len(rows):
                raise ValueError("row_like")
            return data | {"data": _named_rows(cols, rows)}
        case {"columns": list(cols), "rows": list(rows)}:
            return data | {"rows": _named_rows(cols, rows)}
        case {"columns": _, "data": _} | {"columns": _, "rows": _}:
            raise ValueError("row_like")
        case dict() if data and all(isinstance(v, dict) for v in data.values()):
            records = list(data.values())
            cells = (cell for record in records for cell in record.values())
            if all(isinstance(cell, dict) for cell in cells):
                return data  # Scan nested tables at their own level.
            keys = set().union(*records)
            headers = {guard._normalize(key) for key in keys}
            labels = {name.rsplit("_", 1)[-1] for name in headers}
            has_label = bool(labels & (guard._LABELS | {"measure"}))
            named_rows = has_label and any(map(guard._is_count, headers))
            if named_rows:
                count_columns = {
                    key for key in data if guard._is_count(guard._normalize(key))
                }
                if count_columns:
                    # A row mixes labels and counts. A column has one cell type.
                    # Suppression markers are count-shaped; _json_lines checks values.
                    text_cells = {
                        key: {
                            isinstance(cell, str) and not re.fullmatch(r"<[0-9]+", cell)
                            for cell in vector.values()
                            if cell is not None
                        }
                        for key, vector in data.items()
                    }
                    named_rows = not (
                        {True} in text_cells.values()
                        and all(len(kinds) <= 1 for kinds in text_cells.values())
                        and all(True not in text_cells[key] for key in count_columns)
                    )
            numeric_index = all(map(str.isdecimal, data))
            shared_index = len(keys) < sum(map(len, records))
            if not named_rows and (
                all(map(str.isdecimal, keys)) or (shared_index and not numeric_index)
            ):
                rows = {}
                for column, vector in data.items():
                    for index, cell in vector.items():
                        rows.setdefault(index, {})[column] = cell
                return {"index": list(rows), "rows": list(rows.values())}
            flat_record = all(
                not isinstance(cell, (dict, list)) for cell in records[0].values()
            )
            if len(records) > 1 or flat_record or numeric_index:
                return {"index": list(data), "rows": records}
        case dict() if all(isinstance(v, list) for v in data.values()):
            vectors = (col for k, col in data.items() if k not in guard._INTERVALS)
            if any(
                guard._NUMERIC_FIELDS.fullmatch(str(v)) for col in vectors for v in col
            ):
                return _named_rows(data, zip(*data.values(), strict=True))
    return data


def _json_lines(data, floor, times):
    data = _json_table(data)
    if isinstance(data, dict):
        for key, item in data.items():
            if key in times and (item is None or guard._DC_RE.fullmatch(str(item))):
                continue
            name = guard._normalize(key)
            count = guard._is_count(name) or re.match(r"events_|count_|deaths$", name)
            if count and guard._count(item, floor, 1) != item:
                raise ValueError("small_cell")
            yield f"{'timestamp' if name in _RUN_TIMES else name}="
            fields = _RECEIPT_LISTS.get(key, ()) if times is _RUN_TIMES else ()
            yield from _json_lines(item, floor, fields if type(item) is list else ())
    elif isinstance(data, list):
        shaped = any(isinstance(item, (dict, list)) for item in data)
        metadata = all(isinstance(r, dict) and set(times).issuperset(r) for r in data)
        metadata |= all(map(guard.is_definition_record, data))
        for item in data:
            yield from _json_lines(item, floor, ("ts",) if "ts" in times else ())
        if shaped and not metadata and guard._project(data, floor, 1) != data:
            raise ValueError("row_like")
    else:
        yield from str(data).splitlines()


def _jsonl(text: str, _ext: str, min_cell: int) -> list[str]:
    hits = []
    for line in text.splitlines():  # One JSON document per record; blanks fail closed.
        r = json.loads(line, object_pairs_hook=guard._unique_pairs)
        try:  # deliverables_bridge lineage schema: labels and window hour bounds only.
            labels = r["concept"] + (r["check_ids"] or [])
            labels += [r["tool"], r["api"], r["status"]]
            labels += [v for t in r["transform"].values() for v in t.values()]
            pairs = [kv for w in r["window"].values() for kv in w.items()]
            ok = all(k in _HOURS and type(v) in (int, float) for k, v in pairs)
            ok &= len(r) == 7 and all(map(guard._ARTIFACT_ID_VALUE.fullmatch, labels))
        except (TypeError, AttributeError, KeyError):
            ok = False
        hits += sandbox._scan_text(line, ".txt" if ok else ".json", min_cell)
    return hits


def scan_export_bytes(raw: bytes, min_cell: int, *names: str) -> str | None:
    if len(raw) > _MAX:  # Callers certify exactly the bytes scanned here.
        return "export_scan_failed"
    if any(Path(name).suffix.lower() in {".jpg", ".jpeg"} for name in names):
        return "export_jpeg_unsupported"
    try:  # ValueError propagates to the caller's typed refusal.
        for ext in {Path(name).suffix.lower() for name in names} - {""} or {""}:
            hits, lenient = ["unsafe_artifact"], names[0].startswith(_TYPED)
            if ext in _FIGURES:  # Unparseable figure bytes fall back to the text scan.
                hits = guard.scan_figure_file(f"f{ext}", min_cell=min_cell, payload=raw)
            if ext == ".json" and lenient:
                data = json.loads(raw, object_pairs_hook=guard._unique_pairs)
                times = _RUN_TIMES if names[0] == "receipts/run_receipt.json" else ()
                lines = _json_lines(data, min_cell, times if type(data) is dict else ())
                hits = guard.scan_text_lines(lines, min_cell=min_cell)
            elif hits == ["unsafe_artifact"]:
                scan = _jsonl if ext == ".jsonl" else sandbox._scan_text
                text = _mask_citations(raw.decode("utf-8-sig"), ext)
                ext = ".txt" if lenient or ext in _TEXT | _FIGURES else ext
                hits = scan(text, ext, min_cell)
            if hits:
                return "export_small_cell_blocked"
    except (CSVError, IndexError, RecursionError, TypeError):
        return "export_scan_failed"
    return None


def scan_export_workspace(root: Path, min_cell: int = 10) -> tuple[str, str] | None:
    def walk(entry: Path, ancestors: set) -> str | None:
        target = entry.resolve(strict=True)
        if not target.is_relative_to(root):
            return "export_symlink_escape"
        info = target.lstat()
        key = (info.st_dev, info.st_ino)
        if stat.S_ISDIR(info.st_mode):
            if key in ancestors:
                return "export_symlink_invalid"
            for child in sorted(target.iterdir()):
                if error := walk(child, ancestors | {key}):
                    return error
            return None
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return "export_nonregular_file"
        if entry == target == generated:
            return None  # Regenerated from projected results.
        with _open_artifact(root, target.relative_to(root).as_posix()) as file:
            raw = file.read(_MAX + 1)
        return scan_export_bytes(raw, min_cell, target.name, entry.name)

    if not isinstance(root, Path) or type(min_cell) is not int or min_cell < 1:
        return "export_scan_failed", _MSG
    try:
        root = root.resolve(strict=True)
        generated = root / "deliverables/result_tables.json"
        info = root.stat()
        ancestors = {(info.st_dev, info.st_ino)}
        for name in ("work", "deliverables"):
            entry = root / name
            if os.path.lexists(entry) and (error := walk(entry, ancestors)):
                return error, _MESSAGES.get(error, _MSG)
    except (FileNotFoundError, RuntimeError):
        return "export_symlink_invalid", _MSG
    except (OSError, ValueError, CSVError, IndexError):
        return "export_scan_failed", _MSG
    return None
