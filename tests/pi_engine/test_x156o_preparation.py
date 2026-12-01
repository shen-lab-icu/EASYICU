"""Synthetic-only parity and guard coverage for X156-O."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext.m_o_preparation import METHODS
from easyicu.pi_engine.receipts import dispatch_recorded

TABLE = "tables/synthetic.parquet"
MODELS = {method["key"]: method for method in METHODS}
POLICY = {
    "strategy": "multiple_imputation",
    "m": 3,
    "iterations": 3,
    "seed": 427,
    "variables": [{"name": "adjustment", "method": "pmm"}],
}
COVARIATES = ["signal", "adjustment"]
COX = {
    "route": "cox",
    "outcome": "flag",
    "duration": "follow",
    "horizon": 5.0,
    "covariates": COVARIATES,
    "policy": POLICY,
}
PREDICTION = {
    "route": "static_prediction",
    "outcome": "flag",
    "covariates": COVARIATES,
    "policy": POLICY,
}


def term(name, coding="continuous", **options):
    return {
        "name": name,
        "role": "covariate",
        "coding": coding,
        "transform": "identity" if coding == "continuous" else "treatment_contrast",
        **options,
    }


TERMS = [
    term("signal"),
    term(
        "category",
        "categorical",
        levels=["usual-care", "active arm"],
        reference_level="usual-care",
    ),
    term("spline"),
]
CHOICES = [
    {"variable": "signal", "standardize": True},
    {"variable": "spline", "spline_knots": [-1.3, 0.0, 1.5]},
]


def synthetic_frame():
    rng = np.random.default_rng(4266)
    size = 600
    signal = rng.normal(size=size)
    adjustment = rng.normal(size=size)
    flag = rng.random(size) < 1 / (1 + np.exp(-0.65 * signal + 0.4 * adjustment))
    follow = rng.exponential(np.exp(-0.55 * signal + 0.25 * adjustment)) + 0.1
    adjustment[rng.permutation(size)[:180]] = np.nan
    return pd.DataFrame(
        {
            "signal": signal,
            "adjustment": adjustment,
            "flag": flag.astype(int),
            "follow": follow,
            "category": np.where(np.arange(size) % 2, "usual-care", "active arm"),
            "spline": rng.normal(size=size),
            "patient_key": np.arange(size),
        }
    )


def source_frame():
    position = np.arange(60)
    return pd.DataFrame({"age": 25.0 + position, "height": 145.0 + position})


@pytest.fixture
def ctx(tmp_path):
    for name in ("tables", "receipts", "results"):
        (tmp_path / name).mkdir()
    return ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv_demo", "path": str(tmp_path)},
        EngineConfig(engine="pi", disabled_tool_groups=("safeguards",)),
        tmp_path / "guard.jsonl",
    )


@pytest.fixture
def frame(ctx):
    frame = synthetic_frame()
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    return frame


@pytest.fixture
def build(ctx, monkeypatch):
    frame = source_frame()
    stays = list(frame.index)
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *_: (stays, {"source_icu_stays": {"n": len(stays)}}),
    )
    monkeypatch.setattr(tools_data, "group_raw_stays", lambda *_: None)

    def load(key, **_):
        return {key: frame[[key]].reset_index(names="stay_id")}

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    result = dispatch_recorded(
        "pe_data_build_table",
        {
            "name": "synthetic",
            "concepts": [{"key": "age"}, {"key": "height"}],
        },
        ctx,
    )
    assert result["status"] == "ok", result.get("error_code")
    return result


@pytest.fixture(scope="module")
def reference():
    return json.loads(
        Path(__file__)
        .with_name("fixtures")
        .joinpath("x156/o_reference.json")
        .read_text()
    )


def run(ctx, method, params):
    raw = MODELS[method]["run"](ctx, params)
    guarded, status = guard_output(raw.model_dump(mode="json"), ctx)
    assert status == "passed", guarded.get("error_code")
    return guarded


def data(ctx, method, **params):
    result = run(ctx, method, {"table_path": TABLE, **params})
    assert result["status"] == "ok", result.get("data")
    return result["data"]


def parity(actual, expected):
    """Deterministic legacy parity at rel=1e-6 and abs=1e-12."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            parity(actual[key], value)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-12)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    ("rule", "count_field"), [("range_filter", "removed_n"), ("winsorize", "capped_n")]
)
def test_outlier_counts(ctx, build, reference, rule, count_field):
    arguments = {"variable": "age", "rule": rule, "lower": 35, "upper": 64}
    actual = data(ctx, "outlier_rules", rules=[arguments])["audit"]["age"]
    assert actual[count_field] == reference[rule]
    assert actual["rule"] == rule


def test_unit_status(ctx, build, reference):
    actual = data(ctx, "unit_harmonisation", column="height")["database_status"]
    parity(actual, reference["unit"])
    assert actual["eicu"]["status"] == "not_recorded"


def test_coding(ctx, frame, reference):
    result = data(
        ctx, "scaling_coding", terms=TERMS, choices=CHOICES, training_seed=1729
    )
    assert result["fit_scope"] == "training_partition_only"
    parity(result["design"], reference["coding"])


@pytest.mark.parametrize(("name", "model"), [("cox", COX), ("prediction", PREDICTION)])
def test_imputation(ctx, frame, reference, name, model):
    for policy in ("multiple_imputation", "complete_case"):
        actual = data(
            ctx, "missing_data", model=model | {"policy": POLICY | {"strategy": policy}}
        )
        assert actual["primary_policy"] == policy
        parity(actual, reference[name])


@pytest.mark.parametrize("method", MODELS)
@pytest.mark.parametrize("params", [None, {}, {"table_path": ""}])
def test_invalid_parameter_returns_typed_error(ctx, method, params):
    result = run(ctx, method, params)
    assert result["status"] == "error"
    assert result["error_code"]


def test_outlier_small_cells_and_duplicate_rules(ctx, build):
    sparse = {"variable": "age", "rule": "range_filter", "lower": 30, "upper": 90}
    assert (
        data(ctx, "outlier_rules", rules=[sparse])["audit"]["age"]["removed_n"] is None
    )
    complement = sparse | {"upper": 34}
    assert (
        data(ctx, "outlier_rules", rules=[complement])["audit"]["age"]["removed_n"]
        is None
    )
    for rules in (
        [sparse, sparse],
        [sparse | {"variable": " "}],
        [sparse | {"lower": 91}],
    ):
        assert (
            run(ctx, "outlier_rules", {"table_path": TABLE, "rules": rules})["status"]
            == "error"
        )


def test_unit_receipt_cannot_bind_replaced_table(ctx, build):
    path = ctx.workspace / TABLE
    replaced = path.with_suffix(".new")
    source_frame().to_parquet(replaced, index=False)
    replaced.replace(path)
    assert (
        run(ctx, "unit_harmonisation", {"table_path": TABLE, "column": "height"})[
            "status"
        ]
        == "error"
    )


def test_coding_refuses_sparse_levels(ctx, frame):
    frame.loc[frame.index[7:], "category"] = "usual-care"
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    assert (
        run(ctx, "scaling_coding", {"table_path": TABLE, "terms": TERMS})["status"]
        == "error"
    )


def test_imputation_refuses_missing_outcome_and_sparse_events(ctx, frame):
    for series in (
        frame["flag"].where(frame.index != 0),
        (frame.index < 5).astype(int),
    ):
        frame["flag"] = series
        frame.to_parquet(ctx.workspace / TABLE, index=False)
        assert (
            run(ctx, "missing_data", {"table_path": TABLE, "model": COX})["status"]
            == "error"
        )


def test_empty_corrupt_and_linked_tables(ctx, frame):
    args = {"table_path": TABLE, "terms": TERMS}
    path = ctx.workspace / TABLE
    frame.iloc[:0].to_parquet(path, index=False)
    assert run(ctx, "scaling_coding", args)["status"] == "error"
    path.write_bytes(b"corrupt")
    assert run(ctx, "scaling_coding", args)["status"] == "error"
    path.unlink()
    other = ctx.workspace / "results/other.parquet"
    frame.to_parquet(other, index=False)
    path.hardlink_to(other)
    assert run(ctx, "scaling_coding", args)["status"] == "error"
    path.unlink()
    path.symlink_to(other)
    assert run(ctx, "scaling_coding", args)["status"] == "error"
    path.unlink()
    os.mkfifo(path)
    assert run(ctx, "scaling_coding", args)["status"] == "error"


def test_dispatch_through_shared_registry(ctx, build):
    result = dispatch_recorded(
        "pe_methods_ext",
        {
            "method": "unit_harmonisation",
            "params": {"table_path": TABLE, "column": "height"},
        },
        ctx,
    )
    assert result["guard"] == "passed"
    assert result["data"]["database_status"]["miiv"]["status"] == "recorded"


def test_design_dtypes_and_duplicate_roles(ctx, frame):
    frame["integer_float"] = np.where(frame["flag"].eq(1), 1.0, 0.0)
    frame["bool_flag"] = frame["flag"].astype(bool)
    frame["calendar_day"] = pd.date_range("2024-01-01", periods=len(frame))
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    numeric = term("integer_float", "binary", levels=["0", "1"], reference_level="0")
    boolean = term(
        "bool_flag", "binary", levels=["false", "true"], reference_level="false"
    )
    result = data(ctx, "scaling_coding", terms=[numeric, boolean])
    assert result["design"]["term_1"]["reference_level"] == "Level 0"
    for roster in ([numeric, numeric], [term("calendar_day")], [term("patient_key")]):
        assert (
            run(ctx, "scaling_coding", {"table_path": TABLE, "terms": roster})["status"]
            == "error"
        )


def test_imputation_refuses_sparse_missingness(ctx, frame):
    frame["adjustment"] = frame["adjustment"].fillna(0.0)
    frame.loc[frame.index[:5], "adjustment"] = np.nan
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    assert (
        run(ctx, "missing_data", {"table_path": TABLE, "model": COX})["status"]
        == "error"
    )


def test_units_refuse_corrupt_receipt(ctx, build):
    (ctx.workspace / "receipts/analysis_calls.json").write_text("{")
    assert (
        run(ctx, "unit_harmonisation", {"table_path": TABLE, "column": "height"})[
            "status"
        ]
        == "error"
    )
