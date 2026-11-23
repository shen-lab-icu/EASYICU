#!/usr/bin/env python3
"""Find potentially unrounded cohort counts in tracked source comments."""

import argparse
import hashlib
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
COUNT_WORD = (
    r"\b(?:patients?|stays?|admissions?|hospitalizations?|rows?|records?|"
    r"subjects?|encounters?|cases?|deaths?|survivors?|individuals?|"
    r"participants?|episodes?|persons?|people|observations?|events?|visits?|"
    r"samples?|cohorts?)\b"
)
WORDS = re.compile(COUNT_WORD, re.I)
NUMBER = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w.]|,\d)")
EXCLUDED = re.compile(
    r"https?://\S+|\b(?:0x[\da-f]+|(?=[\da-f]*[a-f])[\da-f]{8,})\b|"
    r"\b(?:v(?:ersion)?\s*)?\d+(?:\.\d+){1,}\b|"
    r"\b(?:19|20)\d{2}[-/](?:0?[1-9]|1[0-2])(?:[-/](?:0?[1-9]|[12]\d|3[01]))?\b|"
    r"\b(?:lines?|columns?|cols?|ports?|years?)\s*[:#=]?\s*\d+\b",
    re.I,
)
COMPACT_DATE = re.compile(r"(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])")
REFERENCE = re.compile(
    r"\b[\w.-]+\.(?:pyi?|[jt]sx?|json|md|ya?ml|sh|csv|txt):\d+\b|"
    r"\b(?:issues?|tickets?|sections?|tables?|figures?|pages?|rules?|steps?|"
    r"checks?|errors?|status(?: code)?|http(?: status)?|references?|refs?|row|"
    r"offsets?|indexes?|indices?|positions?|fields?|revision|release)"
    r"\s*[:=#-]?\s*\d+\b",
    re.I,
)
IDENTIFIER = re.compile(
    r"\b(?:\w*_ids?|itemids?|variableids?|omopid|loinc|icd(?:-?\d+)?|atc|"
    r"snomed|cpt|ids?|codes?|item|patient|stay|case|subject|encounter|"
    r"admission|episode|visit|record|event|person|sample|observation|cohort)"
    r"\s*[:=#-]?\s*[`'\"\[(]*\s*\d+(?:\s*(?:[,/–—-]|\band\b|\bor\b)\s*\d+)*\b",
    re.I,
)
MEASUREMENT = re.compile(
    r"\b\d[\d,]*\s*(?:[%‰°]|(?:[kmgt]i?b|b(?:ytes?)?|ns|ms|seconds?|minutes?|"
    r"hours?|days?|weeks?|years?|kg|mg|mm(?:hg)?|ml|px|rem|em|vh|vw)\b)|"
    r"\b\d+\s*(?:[×*^]|\bx\b)\s*\d+",
    re.I,
)
SETTING = re.compile(
    r"\b(?:size|capacity|threshold|cutoff|budget|cap|timeout|epoch|pid|hash|seed|"
    r"width|height|score|workers?|threads?|limit|tokens?(?: count| limit| budget)?)"
    r"(?:\s*=\s*|\s*:\s*|\s+(?:of\s+|is\s+)?)\d+\b|"
    r"\b\w+_\w+\s*[:=]\s*[`'\"]?\d+\b",
    re.I,
)
SCALAR = re.compile(r"(?<![\w\d])[-+]\d[\d,]*\b")
INLINE_CODE = re.compile(
    r"(?<!`)(`{1,2})(?!`|\d[\d,]*\1)[^`]+\1(?!`)|"
    r"\b\w+\(\s*\d+(?:\s*,\s*\d+)*\s*\)"
)
NON_COUNTS = (EXCLUDED, REFERENCE, IDENTIFIER, MEASUREMENT, SETTING, SCALAR, INLINE_CODE)
SAMPLE_SIZE = re.compile(
    r"\b(?:n\s*[=≈~]|(?:sample|cohort)\s+size\s*[:=]?)\s*"
    r"(?:(?:about|approximately|roughly)\s+)?$",
    re.I,
)
CJK_COUNT = re.compile(r"^\s*(?:位患者|[例名人次条行])(?![为為号號次列人作])")
DIRECT_GAP = re.compile(r"[\s:=~≈`*]*(?:(?:about|approximately|roughly|icu)\s+)*", re.I)
DIRECT_AFTER = re.compile(
    DIRECT_GAP.pattern + r"(?:(?:eligible|observed|recorded|untimed)\s+)?" + COUNT_WORD,
    re.I,
)
COUNT_KEY = re.compile(
    r"(?:`(?:[\w-]+:)?" + COUNT_WORD + r"(?::[\w./-]+)?`\s*[:=]?|"
    + COUNT_WORD + r"\s*[:=])\s*$",
    re.I,
)
YEAR_COUNT_PREFIX = re.compile(
    r"(?:^\s*[#/*'\"\s]*|\(\s*|\b(?:counted|total(?:ed|led)?|kept|included|excluded|"
    r"retained|removed|recorded|observed|tallied|about|approximately|roughly|there (?:are|were))\s+)$",
    re.I,
)
COUNT_AFTER = re.compile(
    r"^[\s:=~≈`*]*(?:(?:of|out of)\s+(?:the\s+)?)?(?:[\w-]+\s+){0,3}" + COUNT_WORD,
    re.I,
)
COUNT_BEFORE = re.compile(
    COUNT_WORD
    + r"\s*(?:\(\s*(?:total\s+)?|(?:count|total|number)\s*(?:[:=]\s*|(?:is|was|of)\s+)?|"
    r"(?:were|was|are|is|had|has|have|total(?:ed|led)?|numbered|reached|equal(?:s|ed)?|"
    r"(?:dropped|fell|grew|shrank|increased|decreased)\s+(?:from|to)|from|to)\s+"
    r"(?:(?:about|approximately|roughly|over|under|at least|at most)\s+)?|"
    r"(?:in|across|for)\s+[^;|:]+:\s*)$",
    re.I,
)
COUNT_SERIES = re.compile(
    r"^(?:\s*(?:[/,–—-]|\b(?:to|and|or|of|out of)\b)\s*\d[\d,]*)+",
    re.I,
)
PYTHON = {".py", ".pyi"}
SLASH = {".js", ".jsx", ".ts", ".tsx", ".css", ".rs"}
HASH = {".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".r"}


def match_numbers(line, broad=False):
    """Match count nouns, labelled tallies and sample sizes in strict mode.

    Broad mode also allows intervening prose. Grouped totals and explicit
    sample sizes can resemble years. Bare year-shaped values need a count
    label, a tally at the start of a comment, or wording that introduces one.
    """
    words = list(WORDS.finditer(line))
    excluded = [match.span() for pattern in NON_COUNTS for match in pattern.finditer(line)]
    result = []
    for number in NUMBER.finditer(line):
        value = int(number.group().replace(",", ""))
        if value < 100 or value % 10 == 0:
            continue
        start, end = number.span()
        before, after = line[:start], line[end:]
        if SAMPLE_SIZE.search(before) or CJK_COUNT.match(after):
            result.append(number.span())
            continue
        if COMPACT_DATE.fullmatch(number.group()):
            continue
        if any(start < right and end > left for left, right in excluded):
            continue
        labelled = COUNT_KEY.search(before)
        bare_year = 1900 <= value <= 2100 and "," not in number.group()
        if bare_year and not (labelled or YEAR_COUNT_PREFIX.search(before)):
            continue
        direct = any(
            DIRECT_GAP.fullmatch(line[min(end, word.end()):max(start, word.start())])
            for word in words
            if end <= word.start() or word.end() <= start
        )
        series = COUNT_SERIES.match(after)
        if direct or DIRECT_AFTER.match(after) or labelled or (
            series and DIRECT_AFTER.match(after[series.end():])
        ) or (broad and not bare_year and (
            COUNT_AFTER.match(after)
            or COUNT_BEFORE.search(before)
            or (series and COUNT_AFTER.match(after[series.end():]))
        )):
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
    return "suppressed" if value < 10 else str((value + 5) // 10 * 10)



def is_allowlisted(path, allowlist):
    """Match explicit whole-tree exemptions only."""
    return any(entry.endswith("/") and path.startswith(entry) for entry in allowlist)


def fingerprint(comment):
    """Hash whitespace-normalized comment text without exposing the text."""
    return hashlib.sha256(" ".join(comment.split()).encode("utf-8")).hexdigest()


def comment_fingerprints(path, source, broad):
    # A line can contain several extracted comment fragments: pin the entire
    # matching content on that line, and preserve duplicate occurrences.
    lines = {}
    for line, part in comments(path, source):
        if matches(part, broad=broad):
            lines.setdefault(line, []).append(part)
    return [fingerprint(" ".join(parts)) for parts in lines.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true")
    mode.add_argument("--broad", action="store_true")
    parser.add_argument("--ref", help="scan tracked files at this Git revision")
    parser.add_argument("--write-pins", action="store_true", help="regenerate allowlist pins from the selected tree")
    args = parser.parse_args()
    allowlist = json.loads(ALLOWLIST.read_text(encoding="utf-8"))
    cmd = ["git", "ls-tree", "-r", "--name-only", "-z", args.ref] if args.ref else ["git", "ls-files", "-z"]
    paths = subprocess.check_output(cmd, cwd=ROOT).decode().split("\0")
    if args.write_pins:
        expanded = {}
        for entry, value in allowlist.items():
            reason = value if isinstance(value, str) else value["reason"]
            if entry == "baselines/":
                expanded[entry] = {"reason": "third-party; whole-tree exemption"}
            elif entry.endswith("/"):
                for path in paths:
                    if path.startswith(entry):
                        expanded[path] = {"reason": reason, "strict": [], "broad": []}
            else:
                expanded[entry] = {"reason": reason, "strict": [], "broad": []}
        allowlist = expanded
    else:
        for entry, value in allowlist.items():
            if not isinstance(value, dict) or not isinstance(value.get("reason"), str):
                print("invalid allowlist", file=sys.stderr)
                return 2
            if entry.endswith("/"):
                if entry != "baselines/":
                    print("invalid whole-tree exemption", file=sys.stderr)
                    return 2
            elif any(not isinstance(value.get(key), list) or any(
                not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin)
                for pin in value[key]
            ) for key in ("strict", "broad")):
                print("invalid fingerprints", file=sys.stderr)
                return 2
    counts = Counter()
    pinned = Counter()
    blocking = Counter()
    remaining = {path: Counter(value["broad" if args.broad else "strict"])
                 for path, value in allowlist.items() if not path.endswith("/")}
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
            if args.write_pins:
                if path in allowlist and not path.endswith("/"):
                    for key in ("strict", "broad"):
                        allowlist[path][key] = sorted(comment_fingerprints(path, source, key == "broad"))
                continue
            hits = comment_fingerprints(path, source, args.broad)
        except ValueError as exc:
            print(f"scan failed: {path}: {exc}", file=sys.stderr)
            return 2
        if hits:
            counts[path] = len(hits)
        for hit in hits:
            if is_allowlisted(path, allowlist):
                pinned[path] += 1
            elif remaining.get(path, Counter())[hit]:
                remaining[path][hit] -= 1
                pinned[path] += 1
            else:
                blocking[path] += 1
    if args.write_pins:
        ALLOWLIST.write_text(json.dumps(allowlist, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("pins regenerated")
        return 0
    stale = {path: sum(pins.values()) for path, pins in remaining.items() if sum(pins.values())}
    print(f"lines={display_count(sum(counts.values()))} files={display_count(len(counts))}")
    if pinned:
        print(f"pinned_lines={display_count(sum(pinned.values()))}")
    blocking_count = sum(blocking.values())
    print(f"blocking_lines={display_count(blocking_count) if blocking_count else '0'}")
    if stale:
        print(f"stale_pins={display_count(sum(stale.values()))}")
    for path in sorted(counts.keys() | stale.keys()):
        stale_detail = f" stale={display_count(stale[path])}" if path in stale else ""
        print(f"hits={display_count(counts[path])}{stale_detail}\t{path}")
    return int(bool(blocking))


if __name__ == "__main__":
    sys.exit(main())
