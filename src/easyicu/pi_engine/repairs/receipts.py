"""Write host-generated receipt lines once per sandbox call."""

import json
import os
from dataclasses import asdict

from .records import Attempt
from .workspace import open_directory

_NEW = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW


def write(directory, attempts: list[Attempt], *, root=None):
    lines = [json.dumps(asdict(item), sort_keys=True) for item in attempts]
    if lines:
        with open_directory(directory, root) as dfd:
            fd = os.open("repair.jsonl", _NEW, 0o600, dir_fd=dfd)
            with os.fdopen(fd, "w", encoding="utf-8") as receipt:
                receipt.write("\n".join(lines) + "\n")
