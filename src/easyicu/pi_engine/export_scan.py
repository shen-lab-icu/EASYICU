"""Fail-closed symlink and small-cell scanner for pi_engine exports."""

import os
import stat
from pathlib import Path

from . import guard, sandbox

_MAX, _MSG = 32 * 1024**2, "Export refused by workspace privacy scan."
_OPEN = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_ERR = (OSError, RuntimeError, ValueError, sandbox.csv.Error, IndexError)


def scan_export_workspace(workspace: Path, min_cell: int = 10):
    if not isinstance(workspace, Path) or type(min_cell) is not int or min_cell < 1:
        return "export_scan_failed", _MSG

    def walk(entry: Path, anc: set) -> str | None:
        target, st = entry, os.lstat(entry)
        if stat.S_ISLNK(st.st_mode):
            try:
                target, st = (t := entry.resolve(strict=True)), os.lstat(t)
            except (OSError, RuntimeError):
                return "export_symlink_invalid"
            if target != root and root not in target.parents:
                return "export_symlink_escape"
        elif entry == skip and stat.S_ISREG(st.st_mode):
            return None
        key = (st.st_dev, st.st_ino)
        if stat.S_ISDIR(st.st_mode):
            if key in anc:
                return "export_symlink_invalid"
            kids = sorted(target.iterdir())
            return next(filter(None, (walk(c, anc | {key}) for c in kids)), None)
        if not stat.S_ISREG(st.st_mode):
            return "export_nonregular_file"
        exts = sorted({target.suffix.lower(), entry.suffix.lower()} - {""})
        if not exts:
            return "export_scan_failed"
        with os.fdopen(os.open(target, _OPEN), "rb") as fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode):
                return "export_nonregular_file"
            if fst.st_size > _MAX or len(raw := fh.read(_MAX + 1)) > _MAX:
                return "export_scan_failed"
        for ext in exts:
            if (
                guard.scan_figure_file(f"f{ext}", min_cell=min_cell, payload=raw)
                if ext in {".svg", ".png", ".pdf"}
                else sandbox._scan_text(raw.decode("utf-8-sig"), ext, min_cell)
            ):
                return "export_small_cell_blocked"

    try:
        rst = os.lstat(root := workspace.resolve(strict=True))
        skip = workspace / "deliverables/result_tables.json"
        for name in ("work", "deliverables"):
            if os.path.lexists(p := workspace / name):
                if err := walk(p, {(rst.st_dev, rst.st_ino)}):
                    return err, _MSG
    except _ERR:
        return "export_scan_failed", _MSG
    return None
