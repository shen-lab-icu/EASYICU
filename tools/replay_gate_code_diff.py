#!/usr/bin/env python3
"""Compare per-record blocking codes from an ordered chain of offline manuscript replays."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from easyicu.research_agent.reporting.manuscript_finding_classes import classify_finding_code


class ReplayDiffError(ValueError):
    """An input error that can be printed without exposing file contents or paths."""


@dataclass(frozen=True)
class Change:
    code: str
    direction: str
    commit: str
    unit: str
    record_ids: set[str]


def _load_codes(path: Path) -> dict[str, set[str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        raise ReplayDiffError("Cannot read replay JSON.") from None
    if not isinstance(payload, dict) or payload.get("schema_version") != "easyicu.manuscript_gate_replay/1":
        raise ReplayDiffError("Unsupported replay schema.")
    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ReplayDiffError("Replay must contain corpus records.")

    records = {}
    for row in runs:
        if not isinstance(row, dict):
            raise ReplayDiffError("Invalid replay record.")
        record_id = row.get("run_id")
        if not isinstance(record_id, str) or not re.fullmatch(r"[0-9a-f]{64}", record_id):
            raise ReplayDiffError("Invalid replay record ID.")
        if record_id in records:
            raise ReplayDiffError("Duplicate replay record ID.")
        reasons = row.get("blocking_reasons")
        if not isinstance(reasons, list):
            raise ReplayDiffError("Invalid replay blocking reasons.")
        codes = set()
        for reason in reasons:
            code = reason.get("code") if isinstance(reason, dict) else None
            if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", code):
                raise ReplayDiffError("Invalid replay gate code.")
            codes.add(code)
        records[record_id] = codes
    return records


def _first_changes(replays: list[list[str]]) -> list[Change]:
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    changes = []
    previous = _load_codes(Path(replays[0][2]))
    for commit, unit, path in replays[1:]:
        current = _load_codes(Path(path))
        if previous.keys() != current.keys():
            raise ReplayDiffError("Replay inputs must contain the same corpus records.")

        by_transition: dict[tuple[str, str], set[str]] = defaultdict(set)
        for record_id, after in current.items():
            before = previous[record_id]
            for code in after - before:
                by_transition[code, "appeared"].add(record_id)
            for code in before - after:
                by_transition[code, "disappeared"].add(record_id)
        for (code, direction), record_ids in by_transition.items():
            first = record_ids - seen[code, direction]
            if first:
                changes.append(Change(code, direction, commit, unit, first))
                seen[code, direction].update(first)
        previous = current

    return sorted(changes, key=lambda change: (change.code, change.direction))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="List the baseline first. Use '-' for an unmapped unit. Redirect the report to a private file "
               "when needed: suspect entries contain opaque corpus IDs.",
    )
    parser.add_argument("--replay", metavar=("COMMIT", "UNIT", "JSON"), nargs=3, action="append", required=True)
    replays = parser.parse_args(argv).replay
    if len(replays) < 2:
        parser.error("supply at least two replays in commit order")
    commits = set()
    for commit, unit, _ in replays:
        if not re.fullmatch(r"[0-9a-f]{7,64}", commit) or commit in commits:
            parser.error("supply distinct commit hashes")
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+", unit):
            parser.error("supply a unit label or '-'")
        commits.add(commit)

    try:
        changes = _first_changes(replays)
    except ReplayDiffError as exc:
        print(exc, file=sys.stderr)
        return 2

    print("| Code | Class | Change | Records | Commit | Unit |")
    print("| --- | --- | --- | ---: | --- | --- |")
    suspects = []
    integrity_appeared = False
    for change in changes:
        finding_class = classify_finding_code(change.code)
        category = finding_class if finding_class in {"integrity", "editorial"} else "other"
        unit = "unmapped" if change.unit == "-" else change.unit
        print(f"| {change.code} | {category} | {change.direction} | {len(change.record_ids)} | {change.commit} | {unit} |")
        if change.direction == "appeared" and category == "integrity":
            integrity_appeared = True
            suspects.append((change, unit, "integrity"))
        elif change.unit == "-":
            suspects.append((change, unit, "unmapped"))

    if suspects:
        print("\nSuspects")
        for change, unit, reason in suspects:
            ids = ", ".join(sorted(change.record_ids))
            print(f"- {change.commit} ({unit}), {change.direction} {reason} {change.code}: {ids}")
    return int(integrity_appeared)


if __name__ == "__main__":
    raise SystemExit(main())
