"""Write host-generated receipt lines once per sandbox call."""

import json
from dataclasses import asdict

from .records import Attempt


def write(directory, attempts: list[Attempt]):
    if attempts:
        text = "".join(
            json.dumps(asdict(item), sort_keys=True) + "\n" for item in attempts
        )
        with (directory / "repair.jsonl").open("x", encoding="utf-8") as receipt:
            receipt.write(text)
