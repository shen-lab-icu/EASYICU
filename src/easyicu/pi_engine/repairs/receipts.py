"""Write host-generated receipt lines once per sandbox call."""

import json
from dataclasses import asdict

from .records import Attempt


def write(directory, attempts: list[Attempt]):
    lines = [json.dumps(asdict(item), sort_keys=True) for item in attempts]
    if lines:
        with (directory / "repair.jsonl").open("x", encoding="utf-8") as receipt:
            receipt.write("\n".join(lines) + "\n")
