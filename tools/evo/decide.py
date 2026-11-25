import json
import os
import random
import stat
from collections import Counter, defaultdict
from fractions import Fraction
from math import isfinite, nan
from pathlib import Path
from statistics import mean, quantiles

from .edits import IntegrityError
from .runner import CAUSES, verify_ledger


class Decision(tuple):
    def __new__(cls, delta, ci95, counts):
        result = super().__new__(cls, (delta, ci95))
        result.eligible_checks, result.study_groups, result.coverage = counts
        return result


def _compare(score, commits, seed, resamples):
    studies, before, after = {}, {}, {}
    for commit, arm in zip(commits, (before, after)):
        for row in score(commit):
            item, group = row["item_id"], row["study_group"]
            studies[item] = group
            if row["eligible"] is True:
                agree = row.get("agree")
                arm[item, row["check_id"]] = type(agree) is int and agree == 1
    eligible = before.keys() | after.keys()
    items = defaultdict(list)
    for key in eligible:
        items[key[0]].append(after.get(key, 0) - before.get(key, 0))
    groups = defaultdict(list)
    for item, checks in items.items():
        groups[studies[item]].append(Fraction(sum(checks), len(checks)))
    counts = len(eligible), len(groups), len(studies)
    if not groups:
        return Decision(nan, (nan, nan), counts)
    effects = [100 * mean(groups[group]) for group in sorted(groups)]
    choose, size = random.Random(seed).choices, len(effects)
    boot = [mean(choose(effects, k=size)) for _ in range(resamples)]
    cuts = quantiles(boot, n=40, method="inclusive") if resamples > 1 else boot
    ci = float(cuts[0]), float(cuts[-1])
    return Decision(float(mean(effects)), ci, counts)


def private_path(path, runner_roots):
    roots = [Path(root).resolve() for root in runner_roots]
    overlaps = any(path.is_relative_to(root) or path in root.parents for root in roots)
    if not roots or path != path.resolve() or overlaps:
        raise IntegrityError("decision custody")
    return path


def make_evaluate(
    score_decision, private_dir, *, seed, resamples=10000, runner_roots=(Path.cwd(),)
):
    """Check custody before scoring. Supply every runner tree in runner_roots."""
    path = Path(private_dir)
    try:
        info = private_path(path, runner_roots).stat()
    except (OSError, RuntimeError, ValueError) as error:
        raise IntegrityError(type(error).__name__) from None
    owned = info.st_mode == stat.S_IFDIR | 0o700 and info.st_uid == os.getuid()
    if not owned:
        raise IntegrityError("invalid evaluator directory")
    valid_seed = seed is None or type(seed) is int
    if not valid_seed or type(resamples) is not int or resamples < 1:
        raise ValueError("invalid bootstrap settings")

    def evaluate(incumbent, candidate):
        try:
            if seed is None:
                return score_decision(incumbent, candidate)
            return _compare(score_decision, (incumbent, candidate), seed, resamples)
        except Exception as error:
            raise IntegrityError(type(error).__name__) from None

    return evaluate


def _rows(path):
    return map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())


def _effect(row):
    delta, ci = row.get("delta_pp"), row.get("ci95")
    values = [delta, *ci] if isinstance(ci, list) and len(ci) == 2 else [None]
    if any(type(x) not in (int, float) or not isfinite(x) for x in values):
        delta = ci = None
    return {"delta_pp": delta, "ci95": ci, "accept": row["accept"] is True}


def _rounded(count):
    return count // 10 * 10 if count >= 10 else None


def report(ledger_path, queries_path):
    metrics = "candidates bundles promotes probe_rejections evolve_regressions"
    try:
        verify_ledger(ledger_path)
        queries = {row["receipt_id"]: _effect(row) for row in _rows(queries_path)}
        counts, effects = defaultdict(Counter), defaultdict(list)
        for row in _rows(ledger_path):
            number, kind = row["round"], row["kind"]
            count = counts[number]
            count[kind + "s"] += 1
            if kind == "reject" and row.get("reason") == "probe":
                count["probe_rejections"] += 1
            if kind == "probe":
                count["evolve_regressions"] += row.get("evolve_regressions", 0)
            if kind == "failure_selected":
                count[row["cause"]] += 1
            if kind == "oracle_query":
                effects[number].append(queries[row["receipt"]["receipt_id"]])
        return {
            number: {
                "queries": effects[number],
                "causes": {cause: _rounded(c[cause]) for cause in sorted(CAUSES)},
                **{metric: _rounded(c[metric]) for metric in metrics.split()},
            }
            for number, c in sorted(counts.items())
            if number > 0
        }
    except Exception as error:
        raise IntegrityError(type(error).__name__) from None
