"""X197 overall residual: reviewer probes (rvlb_x197fx3) plus multi-hidden-cell grids (synthetic)."""

import json
from fractions import Fraction
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch

TABLE = "tables/synthetic.parquet"
TOOL = "pe_methods_prediction_validation"
VALIDATION = {
    "unit_id_column": "unit_key",
    "subject_id_column": "subject_key",
    "split_column": "split",
    "outcome_column": "flag",
    "probability_column": "score",
    "evaluation_split": "check",
    "analysis_unit": "subject",
    "thresholds": [0.4],
    "calibration_bins": 3,
}


def build(tmp_path, sizes, events):
    ws = tmp_path.resolve()
    (ws / "tables").mkdir()
    ctx = ToolContext(
        "synthetic", "review", ws, {}, EngineConfig(engine="pi"), ws / "guard.jsonl"
    )
    idx = np.arange(sum(sizes))
    labels = [f"g{i}" for i in range(len(sizes))]
    # unit_alias swaps the key ranges of the first two groups (prior P0 probe).
    a, b = sizes[0], sizes[1]
    frame = pd.DataFrame(
        {
            "unit_key": idx,
            "unit_alias": np.r_[idx[a : a + b], idx[:a], idx[a + b :]],
            "subject_key": idx,
            "split": "check",
            "flag": np.concatenate(
                [np.repeat([1, 0], [e, s - e]) for s, e in zip(sizes, events)]
            ),
            "score": 0.12 + idx % 7 / 20 + idx / 1000,
            "group": np.repeat(labels, sizes),
            "alias_group": np.repeat([l[::-1] + "x" for l in labels], sizes),
        }
    )
    frame.to_parquet(ws / TABLE, index=False)
    return ctx, labels


def publish(ctx, axes, unit="unit_key"):
    model = {
        "validation": VALIDATION | {"unit_id_column": unit},
        "subgroups": [{"column": c, "levels": list(l)} for c, l in axes],
    }
    r = dispatch(TOOL, {"table_path": TABLE, "model": model}, ctx)
    assert r["status"] == "ok" and r["guard"] == "passed"
    return json.loads((ctx.workspace / r["files"][0]).read_text())


def visible_n(data):
    out = []
    for part, cells in data.get("subgroups", {}).items():
        if not isinstance(cells, dict):
            continue
        for cell in cells.values():
            if isinstance(cell, dict) and cell.get("event_rate") is not None:
                out.append(part)
    return out


def exact(cell):
    f = Fraction(cell["event_rate"]).limit_denominator(100)
    (n,) = [c for c in range(cell["n"] - 5, cell["n"] + 5) if c % f.denominator == 0]
    return n


def test_prior_unit_key_and_permutations_show_nothing(tmp_path):
    ctx, labels = build(tmp_path, (30, 30, 1), (13, 17, 1))
    alias = ["".join(reversed(l)) + "x" for l in labels]
    reqs = [
        ((("group", p),), u)
        for p in permutations(labels)
        for u in ("unit_key", "unit_alias")
    ]
    reqs += [
        ((("group", labels), ("alias_group", alias)), u)
        for u in ("unit_key", "unit_alias")
    ]
    reqs += [((("alias_group", alias), ("group", (*labels, "unused"))), "unit_alias")]
    for axes, unit in reqs:
        assert visible_n(publish(ctx, axes, unit)) == []


def test_two_small_cells_residual(tmp_path):
    ctx, labels = build(tmp_path, (30, 30, 4, 3), (13, 17, 2, 1))
    data = publish(ctx, (("group", labels),))
    vis = [
        c
        for c in data["subgroups"]["axis_1"].values()
        if c.get("event_rate") is not None
    ]
    overall = data.get("performance", {})
    withheld = overall.get("status") == "withheld"
    residual = None
    if not withheld and vis:
        residual = exact(overall | {"n": data["n"]}) - sum(exact(c) for c in vis)
    assert withheld or not vis or residual >= 10, f"residual {residual}"


@pytest.mark.parametrize("seed", range(12))
def test_hidden_union_below_floor_withholds_overall(tmp_path, seed):
    rng = np.random.default_rng(seed)
    small = rng.integers(1, 6, size=rng.integers(2, 4))
    sizes = (30, 30, *map(int, small))
    events = tuple(max(1, s // 2) for s in sizes)
    ctx, labels = build(tmp_path, sizes, events)
    data = publish(ctx, (("group", labels),))
    shown = [
        c
        for c in data["subgroups"]["axis_1"].values()
        if c.get("event_rate") is not None
    ]
    # The hidden cells together stay below the floor, so the overall must not be released.
    assert sum(small) < 10 * 2 and shown
    assert data["performance"] == {"status": "withheld"} and "n" not in data
