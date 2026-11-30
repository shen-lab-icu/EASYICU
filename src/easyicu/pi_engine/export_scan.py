"""Fail-closed symlink and small-cell scanner for pi_engine exports."""

import os
import stat
from csv import Error as CSVError
from pathlib import Path

from . import guard, sandbox
from .tools_results import _open_artifact

_MAX, _MSG = 32 * 1024**2, "Export refused by workspace privacy scan."
_TEXT = {".bib", ".log", ".py", ".jsonl"}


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
        if len(raw) > _MAX:
            return "export_scan_failed"
        extensions = {target.suffix.lower(), entry.suffix.lower()} - {""}
        for ext in extensions or {""}:
            ext = ".txt" if ext in _TEXT else ext
            if ext in {".svg", ".png", ".pdf"}:
                hits = guard.scan_figure_file(f"f{ext}", min_cell=min_cell, payload=raw)
            else:
                hits = sandbox._scan_text(raw.decode("utf-8-sig"), ext, min_cell)
            if hits:
                return "export_small_cell_blocked"
        return None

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
