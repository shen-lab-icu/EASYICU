"""Host-side file operations for sandbox repair and rollback."""

import os
import shutil
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path

@contextmanager
def open_directory(path: Path, root: Path | None = None):
    if root is not None and (not path.is_relative_to(root) or ".." in path.parts):
        raise OSError("directory_outside_workspace")
    parts = (path,) if root is None else (root, *path.relative_to(root).parts)
    with ExitStack() as stack:
        fd = None
        for part in parts:
            fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            stack.callback(os.close, fd)
        yield fd


def write_script(directory: Path, content: str, root: Path) -> None:
    name = "analysis.py"
    with open_directory(directory, root) as dfd:
        if not stat.S_ISREG(os.stat(name, dir_fd=dfd, follow_symlinks=False).st_mode):
            raise OSError("unsafe_script_target")
        fd = os.open(name, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise OSError("unsafe_script_target")
            os.ftruncate(fd, 0)
            handle.write(content)


def purge(workspace: Path, run: str, code_dir: Path) -> OSError | None:
    error = None
    for parent, name in ((workspace / "results", run), (workspace / "figures", run), (code_dir, "generated")):
        try:
            with open_directory(parent, workspace) as dfd:
                shutil.rmtree(f"/proc/self/fd/{dfd}/{name}")
        except FileNotFoundError:
            continue
        except OSError as exc:
            error = error or exc
    return error
