"""Fail-closed symlink and small-cell scanner for pi_engine exports."""

import json
import os
import stat
from csv import Error as CSVError
from pathlib import Path

from . import guard, sandbox
from .tools_results import _open_artifact

_MAX, _MSG = 32 * 1024**2, "Export refused by workspace privacy scan."
_TEXT, _FIGURES = {".bib", ".log", ".py"}, {".svg", ".png", ".pdf"}
_LINEAGE = {"tool", "api", "concept", "window", "transform", "status", "check_ids"}
_HOURS, _TYPED = {"start_hours", "end_hours"}, ("manuscript/", "receipts/", "results/")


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
            ok = ok and r.keys() == _LINEAGE and all(map(str.__instancecheck__, labels))
        except (TypeError, AttributeError, KeyError):
            ok = False
        hits += sandbox._scan_text(line, ".txt" if ok else ".json", min_cell)
    return hits


def scan_export_bytes(raw: bytes, min_cell: int, *names: str) -> str | None:
    if len(raw) > _MAX:  # Callers certify exactly the bytes scanned here.
        return "export_scan_failed"
    try:  # ValueError propagates to the caller's typed refusal.
        for ext in {Path(name).suffix.lower() for name in names} - {""} or {""}:
            hits, lenient = ["unsafe_artifact"], names[0].startswith(_TYPED)
            if ext in _FIGURES:  # Unparseable figure bytes fall back to the text scan.
                hits = guard.scan_figure_file(f"f{ext}", min_cell=min_cell, payload=raw)
            if hits == ["unsafe_artifact"]:
                scan = _jsonl if ext == ".jsonl" else sandbox._scan_text
                ext = ".txt" if lenient or ext in _TEXT | _FIGURES else ext
                hits = scan(raw.decode("utf-8-sig"), ext, min_cell)
            if lenient:  # Citations, receipts and typed records carry ids and times.
                hits = [h for h in hits if h in ("small_cell", "unsafe_artifact")]
            if hits:
                return "export_small_cell_blocked"
    except (CSVError, IndexError, RecursionError):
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
                return error, _MSG
    except (FileNotFoundError, RuntimeError):
        return "export_symlink_invalid", _MSG
    except (OSError, ValueError, CSVError, IndexError):
        return "export_scan_failed", _MSG
    return None
