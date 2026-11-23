#!/usr/bin/env python3
"""Audit provenance of long integers in source comments without printing them."""

import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from tools.check_unrounded_count_comments import HASH, PYTHON, SLASH, comments, display_count

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "tools" / "id_provenance_allowlist.json"
CONFIG = ROOT / "tools" / "comment_identifier_config.json"
# Versioned domain salt for the SHA-256 pins in comment_identifier_config.json.
UNCLASSIFIED_SALT = b"EasyICU comment identifier provenance v1:"
INTEGER = re.compile(r"(?<![\w.])\d{7,}(?![\w.])")
DATE = re.compile(r"(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\Z")
BEFORE = re.compile(r"\b(?:size|bytes?|rss|timeout|epoch|build|pid|hash)\b[^\d\n]{0,20}$", re.I)
AFTER = re.compile(r"^\s*(?:bytes?|kib|mib|gib|ns|ms|rows?|lines?)\b", re.I)
ID_KEY = re.compile(r"(?:^|_)(?:ids?|itemids?|variableids?|omopid)$", re.I)


def classify_integers(line, provenance, dictionary_ids):
    """Return each long integer with its provenance or rule-based category."""
    result = []
    for match in INTEGER.finditer(line):
        value = match.group()
        if DATE.fullmatch(value):
            continue
        number = int(value)
        if value in provenance:
            kind = provenance[value]
        elif value in dictionary_ids:
            kind = "dictionary"
        elif (BEFORE.search(line[:match.start()]) or AFTER.match(line[match.end():])
              or 10**9 <= number < 2 * 10**9 or 10**12 <= number < 2 * 10**12):
            kind = "quantity"
        else:
            kind = "unclassified"
        result.append((value, kind))
    return result


def dictionary_ids():
    found = set()
    def collect(value):
        if isinstance(value, int) and not isinstance(value, bool):
            found.add(str(value))
        elif isinstance(value, str) and value.isdecimal():
            found.add(value)
        elif isinstance(value, list):
            for item in value:
                collect(item)
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if ID_KEY.search(key):
                    collect(child)
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    for path in (ROOT / "src" / "easyicu" / "data").glob("concept-dict*.json"):
        visit(json.loads(path.read_text(encoding="utf-8")))
    return found


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw = PROVENANCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["provenance_sha256"]:
        print("provenance allowlist integrity check failed", file=sys.stderr)
        return 1
    entries = json.loads(raw)["entries"]
    provenance = {str(entry["value"]): entry["class"] for entry in entries}
    ids = dictionary_ids()
    grouped = defaultdict(set)
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for path in paths:
        if not path or (Path(path).suffix and Path(path).suffix.lower() not in PYTHON | SLASH | HASH):
            continue
        try:
            source = (ROOT / path).read_text(encoding="utf-8")
        except (FileNotFoundError, UnicodeDecodeError, IsADirectoryError):
            continue
        try:
            for _, line in comments(path, source):
                for value, kind in classify_integers(line, provenance, ids):
                    grouped[kind].add(value)
        except ValueError:
            print(f"scan failed: {path}", file=sys.stderr)
            return 2
    for kind in ("public_demo", "synthetic", "dictionary", "quantity", "unclassified"):
        print(f"{kind}={display_count(len(grouped[kind]))}")
    observed = {
        hashlib.sha256(UNCLASSIFIED_SALT + value.encode("utf-8")).hexdigest()
        for value in grouped["unclassified"]
    }
    # Retire pins as comments are cleaned up. New values need classified provenance.
    unexpected = observed.difference(config["unclassified_sha256"])
    if unexpected:
        print(f"unpinned unclassified={display_count(len(unexpected))}", file=sys.stderr)
    return int(bool(unexpected))


if __name__ == "__main__":
    sys.exit(main())
