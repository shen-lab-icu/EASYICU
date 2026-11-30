"""Write host-generated receipt lines once per sandbox call."""

import json
import os
import shutil
import stat
from dataclasses import asdict
from pathlib import Path

from .records import Attempt

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_NEW = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW


def _open_dir(directory, root=None) -> int:
    path = Path(directory)
    if root is not None:
        anchor = Path(root).resolve(strict=True)
        if path.resolve(strict=True) != path or not path.is_relative_to(anchor):
            raise OSError("directory_outside_workspace")
    return os.open(path, _DIR)


def write_script(directory, content: str, root=None, name: str = "analysis.py") -> None:
    if name in {"", ".", ".."} or "/" in name or "\\" in name:
        raise OSError("unsafe_script_target")
    dfd = _open_dir(directory, root)
    try:
        if not stat.S_ISREG(os.stat(name, dir_fd=dfd, follow_symlinks=False).st_mode):
            raise OSError("unsafe_script_target")
        fd = os.open(name, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise OSError("unsafe_script_target")
            os.ftruncate(fd, 0)
            handle.write(content)
    finally:
        os.close(dfd)


def purge(ws: Path, run: str, code_dir: Path) -> OSError | None:
    err = None
    for p in (ws / "results" / run, ws / "figures" / run, code_dir / "generated"):
        try:
            if not (p.parent.is_symlink() or p.is_symlink()) and p.is_dir():
                shutil.rmtree(p)
        except OSError as exc:
            err = err or exc
    return err


def write(directory, attempts: list[Attempt] | None, *, root=None):
    lines = [json.dumps(asdict(item), sort_keys=True) for item in attempts or ()]
    if not lines:
        return
    dfd = _open_dir(directory, root)
    try:
        fd = os.open("repair.jsonl", _NEW, 0o600, dir_fd=dfd)
        with os.fdopen(fd, "w", encoding="utf-8") as receipt:
            receipt.write("\n".join(lines) + "\n")
    finally:
        os.close(dfd)
