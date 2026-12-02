"""Write host-generated receipt lines once per sandbox call."""

import json
import os
from dataclasses import asdict

from .records import Attempt
from .workspace import open_directory

# Windows has no O_NOFOLLOW; the module must still import there (platform import smoke).
_NEW = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)


def write(directory, attempts: list[Attempt], *, root=None):
    lines = [json.dumps(asdict(item), sort_keys=True) for item in attempts]
    if lines:
        with open_directory(directory, root) as dfd:
            pending, name = ".repair.jsonl.tmp", "repair.jsonl"
            fd = os.open(pending, _NEW, 0o600, dir_fd=dfd)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as receipt:
                    receipt.write("\n".join(lines) + "\n")
                    receipt.flush()
                    os.fsync(fd)
                if name in os.listdir(dfd):
                    raise FileExistsError(name)
                os.rename(pending, name, src_dir_fd=dfd, dst_dir_fd=dfd)
            except BaseException:
                os.unlink(pending, dir_fd=dfd)
                raise
