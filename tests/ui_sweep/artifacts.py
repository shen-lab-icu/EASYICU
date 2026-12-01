"""Read a completed synthetic sweep and validate its artifact references."""

import argparse
import json
import stat
from collections import Counter
from itertools import product

from tests.ui_sweep.seed import validate_private_dir
from tests.ui_sweep.sweep import DEFAULT_LANGS, SCREEN_SPECS, parse_viewport

SCREENS = {screen for screen, *_ in SCREEN_SPECS}
BLOCKING = {"text_overlap", "horizontal_overflow", "chrome_scrollbar", "empty_page"}
AXE = "axe_violation"
ADVISORY = "clipped_text truncated_title outside_viewport console_error network_error"
CHECKS = BLOCKING | {AXE} | set(ADVISORY.split())
SEVERITIES = {"error", "warning", "serious", "critical"}
INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError)


def cli(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--sweep-dir", required=True)
    return parser


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def artifact(path, *, optional=False):
    if path.resolve() != path:
        raise ValueError("artifact must not traverse a symlink")
    if optional and not path.exists():
        return None
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("artifact must be a regular file with one link")
    return path


def decode(text):
    return json.loads(text, object_pairs_hook=unique_object)


def load_sweep(directory):
    root = validate_private_dir(directory, label="sweep-dir")
    meta = decode(artifact(root / "summary.json").read_text(encoding="utf-8"))
    langs, viewports = meta["langs"], meta["viewports"]
    for values in (langs, viewports):
        if type(values) is not list or not values or len(set(values)) != len(values):
            raise ValueError("missing or duplicate sweep languages or viewports")
    if not set(langs) <= set(DEFAULT_LANGS):
        raise ValueError("invalid sweep languages")
    for vp in viewports:
        if vp != "{}x{}".format(*parse_viewport(vp)):
            raise ValueError("invalid screenshot viewport")
    shots = {}
    for screen, _, states, _ in SCREEN_SPECS:
        for state, lang, vp in product(states, langs, viewports):
            path = f"shots/{screen.replace('/', '__')}/{state}/{lang}_{vp}.png"
            if artifact(root / path, optional=True):
                shots[path] = (screen, state, lang, vp)
    if not shots:
        raise ValueError("incomplete screenshot inventory")
    rows = []
    with artifact(root / "findings.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = decode(line)
            ctx = tuple(row[k] for k in ("screen", "state", "lang", "viewport"))
            selectors = row["selectors"]
            if shots[row["screenshot"]] != ctx or row["check"] not in CHECKS:
                raise ValueError("invalid finding reference")
            if type(selectors) is not list or not all(s.strip() for s in selectors):
                raise ValueError("invalid finding selectors")
            if row["severity"] not in SEVERITIES:
                raise ValueError("invalid finding")
            rows.append(row)
    expected = dict(
        total_pages=len(shots), total_screenshots=len(shots), total_findings=len(rows)
    )
    for key, n in expected.items():
        if type(meta[key]) is not int or meta[key] != n:
            raise ValueError("incomplete sweep inventory")
    recorded = meta["by_check"]
    if recorded != Counter(r["check"] for r in rows):
        raise ValueError("incomplete finding inventory")
    return root, shots, rows
