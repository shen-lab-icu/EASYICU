#!/usr/bin/env python3
"""Find potentially unrounded cohort counts in tracked source comments."""

import argparse
import io
import json
import re
import subprocess
import sys
import tokenize
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "tools" / "unrounded_count_comments_allowlist.json"
WORDS = re.compile(
    r"\b(?:patients?|stays?|admissions?|hospitalizations?|rows?|records?|"
    r"subjects?|encounters?|cases?|deaths?|survivors?|individuals?|"
    r"participants?|episodes?|persons?|people|observations?|events?|visits?|"
    r"samples?|cohorts?)\b|\bn\s*=|位患者|[例名人次条行]", re.I
)
NUMBER = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w.]|,\d)")
EXCLUDED = re.compile(
    r"https?://\S+|\b(?:0x[\da-f]+|[\da-f]{8,})\b|"
    r"\b(?:v(?:ersion)?\s*)?\d+(?:\.\d+){1,}\b|"
    r"\b(?:lines?|columns?|cols?|ports?|years?)\s*[:#=]?\s*\d+\b",
    re.I,
)
PYTHON = {".py", ".pyi"}
SLASH = {".js", ".jsx", ".ts", ".tsx", ".css", ".rs"}
HASH = {".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".r"}


def match_numbers(line, broad=False):
    """Return spans of suspicious numbers; never print matched text."""
    words = list(WORDS.finditer(line))
    if not words:
        return []
    excluded = [m.span() for m in EXCLUDED.finditer(line)]
    result = []
    for number in NUMBER.finditer(line):
        value = int(number.group().replace(",", ""))
        if value < 100 or value % 10 == 0 or 1900 <= value <= 2100:
            continue
        if any(number.start() < end and number.end() > start for start, end in excluded):
            continue
        if broad or any(
            re.fullmatch(r"[\s:=~≈]*(?:(?:about|approximately|icu)\s+)*", line[min(number.end(), word.end()):max(number.start(), word.start())], re.I)
            for word in words if number.end() <= word.start() or word.end() <= number.start()
        ):
            result.append(number.span())
    return result


def matches(line, broad=False):
    return bool(match_numbers(line, broad))


def python_comments(source):
    at_start = True
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            kind, value, start, _, _ = token
            if kind == tokenize.COMMENT:
                yield start[0], value
            elif kind == tokenize.STRING and at_start:
                for offset, line in enumerate(value.splitlines()):
                    yield start[0] + offset, line
                at_start = False
            elif kind == tokenize.NEWLINE:
                at_start = True
            elif kind not in (tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER):
                at_start = False
    except (tokenize.TokenError, IndentationError) as exc:
        raise ValueError("cannot tokenize Python source") from exc


def slash_comments(source):
    """Extract slash comments while ignoring quoted strings."""
    i = 0
    line = 1
    quote = None
    block = False
    while i < len(source):
        c = source[i]
        if block:
            end = source.find("*/", i)
            end = len(source) if end < 0 else end
            value = source[i:end]
            for offset, part in enumerate(value.split("\n")):
                yield line + offset, part
            line += value.count("\n")
            i = min(end + 2, len(source))
            block = False
        elif quote:
            if c == "\\":
                if i + 1 < len(source) and source[i + 1] == "\n":
                    line += 1
                i += 2
            else:
                if c == quote:
                    quote = None
                if c == "\n":
                    line += 1
                i += 1
        elif c in "'\"`":
            quote = c
            i += 1
        elif source.startswith("//", i):
            end = source.find("\n", i)
            end = len(source) if end < 0 else end
            yield line, source[i:end]
            i = end
        elif source.startswith("/*", i):
            block = True
            i += 2
        else:
            line += c == "\n"
            i += 1


def hash_comments(source):
    for lineno, line in enumerate(source.splitlines(), 1):
        quote = None
        escaped = False
        for i, c in enumerate(line):
            if escaped:
                escaped = False
            elif c == "\\" and quote:
                escaped = True
            elif quote:
                if c == quote:
                    quote = None
            elif c in "'\"":
                quote = c
            elif c == "#":
                yield lineno, line[i:]
                break


def comments(path, source):
    suffix = Path(path).suffix.lower()
    if suffix in PYTHON:
        return python_comments(source)
    if suffix in SLASH:
        return slash_comments(source)
    if suffix in HASH or (not suffix and source.startswith("#!") and "sh" in source.splitlines()[0]):
        return hash_comments(source)
    return ()


def display_count(value):
    """Apply the terminal disclosure rule to aggregate counts."""
    return "<10" if value < 10 else str((value + 5) // 10 * 10)



def is_allowlisted(path, allowlist):
    return any(path.startswith(entry) if entry.endswith("/") else path == entry for entry in allowlist)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true")
    mode.add_argument("--broad", action="store_true")
    parser.add_argument("--ref", help="scan tracked files at this Git revision")
    args = parser.parse_args()
    allowlist = json.loads(ALLOWLIST.read_text(encoding="utf-8"))
    cmd = ["git", "ls-tree", "-r", "--name-only", "-z", args.ref] if args.ref else ["git", "ls-files", "-z"]
    paths = subprocess.check_output(cmd, cwd=ROOT).decode().split("\0")
    counts = Counter()
    for path in paths:
        if not path or Path(path).suffix.lower() not in PYTHON | SLASH | HASH and Path(path).suffix:
            continue
        if args.ref:
            data = subprocess.check_output(["git", "show", f"{args.ref}:{path}"], cwd=ROOT)
        else:
            try:
                data = (ROOT / path).read_bytes()
            except FileNotFoundError:
                continue
        try:
            source = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        try:
            hits = {line for line, part in comments(path, source) if matches(part, broad=args.broad)}
        except ValueError as exc:
            print(f"scan failed: {path}: {exc}", file=sys.stderr)
            return 2
        if hits:
            counts[path] = len(hits)
    print(f"lines={display_count(sum(counts.values()))} files={display_count(len(counts))}")
    for path, count in sorted(counts.items()):
        print(f"{display_count(count)}\t{path}")
    return int(any(not is_allowlisted(path, allowlist) for path in counts))


if __name__ == "__main__":
    sys.exit(main())
