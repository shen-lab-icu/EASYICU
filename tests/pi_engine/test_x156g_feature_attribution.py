"""Synthetic legacy parity and disclosure tests for X156-G."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext.m_g_feature_attribution import METHODS
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.workspace import EngineWorkspace

FEATURES = ["age", "weight", "bmi"]
TARGET = "height"
ARGS = dict(
    table_path="tables/evaluation.parquet",
    training_table_path="tables/training.parquet",
    features=FEATURES,
    target=TARGET,
    tree="DecisionTreeRegressor",
)
REFERENCE = Path(__file__).parent / "fixtures/x156/g_reference.json"
METHOD = METHODS[0]


def synthetic_frame():
    rng = np.random.default_rng(617)
    age = rng.normal(60, 8, 103)
    weight = rng.normal(72, 14, 103)
    target = 1.5 + 0.6 * (age > 60) + 0.1 * (weight > 70)
    return pd.DataFrame(dict(age=age, weight=weight, bmi=25.0, height=target))


@pytest.fixture
def case(tmp_path, monkeypatch):
    workspace = EngineWorkspace(tmp_path, "synthetic", "shap")
    source = {"database": "miiv", "path": str(tmp_path)}
    ctx = workspace.create_run("synthetic", "shap", source, EngineConfig(engine="pi"))
    frame = synthetic_frame()
    state = SimpleNamespace(selected=range(60))

    def load(column, _database, _source, identifier, selected, **_kwargs):
        return pd.DataFrame(
            {identifier: selected, column.key: frame.loc[selected, column.key]}
        ), None

    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda *_: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda *_: "stay_id")

    def select(*_):
        selected = list(state.selected)
        return selected, {"source_icu_stays": {"n": len(selected)}}

    monkeypatch.setattr(tools_data, "_select_stays", select)
    monkeypatch.setattr(tools_data, "_load_column", load)

    def build(name, columns):
        params = {"name": name, "concepts": [{"key": key} for key in columns]}
        result = dispatch_recorded("pe_data_build_table", params, ctx)
        assert result["status"] == "ok", result.get("error_code")

    build("training", [*FEATURES, TARGET])
    state.selected = range(60, len(frame))
    build("evaluation", list(reversed(FEATURES)))
    return ctx, frame


@pytest.mark.parametrize("tree", ["DecisionTreeRegressor", "XGBRegressor"])
def test_legacy_aggregate_parity(case, tree):
    pytest.importorskip("shap")
    if tree.startswith("XGB"):
        pytest.importorskip("xgboost")
    ctx, _ = case
    assert METHOD["hub_keys"] == ("prediction.feature_attribution",)
    params = METHOD["params_model"].model_validate({**ARGS, "tree": tree})
    result, decision = guard_output(METHOD["run"](ctx, params), ctx)
    assert decision == "passed" and result["status"] == "ok", result.get("error_code")
    data = result["data"]
    assert set(data) == {"method", "model_kind", "n", "base_value", "attribution"}
    assert data["model_kind"] == tree and data["n"] == 40
    values = list(data["attribution"].values())
    assert [item["feature"] for item in values] == FEATURES
    expected = json.loads(REFERENCE.read_text())[tree]
    # Deterministic legacy TreeExplainer, rel=1e-6 and abs=1e-9.
    tolerance = dict(rel=1e-6, abs=1e-9)
    assert data["base_value"] == pytest.approx(expected["base_value"], **tolerance)
    assert [item["mean_abs_shap"] for item in values] == pytest.approx(
        expected["mean_abs_shap"], **tolerance
    )
    assert values[-1]["mean_abs_shap"] == 0
    (path,) = result["files"]
    assert json.loads((ctx.workspace / path).read_text()) == data


@pytest.mark.parametrize(
    "params",
    [
        None,
        {},
        {**ARGS, "features": [" "]},
        {**ARGS, "features": ["age", "age"]},
        {**ARGS, "target": "age"},
        {**ARGS, "tree": "LinearRegression"},
        {**ARGS, "max_depth": True},
        {**ARGS, "training_table_path": "tables/../tables/training.parquet"},
        *[
            {**ARGS, "features": [name]}
            for name in ("PatientUnitStayID", "chart_time", "2024-01-01")
        ],
    ],
)
def test_invalid_arguments(params):
    assert METHOD["run"](None, params)["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize("n", [0, 9])
def test_small_cells_stop_before_fit(case, n, monkeypatch):
    monkeypatch.setattr(sys.modules[METHOD["run"].__module__], "_fit", None)
    ctx, frame = case
    path = ctx.workspace / ARGS["table_path"]
    frame.loc[range(n), FEATURES].to_parquet(path, index=False)
    result, decision = guard_output(METHOD["run"](ctx, ARGS), ctx)
    assert decision == "passed" and result["error_code"] == "method_small_cell"
    assert result["data"] == {} and result["files"] == []
    assert not any((ctx.workspace / "results").glob("feature_attribution_*.json"))


@pytest.mark.parametrize(
    "invalid", [True, pd.Timestamp("2024-01-01"), float("inf"), None]
)
def test_invalid_matrix_has_typed_error(case, invalid):
    ctx, frame = case
    frame[FEATURES].assign(age=invalid).to_parquet(
        ctx.workspace / ARGS["table_path"], index=False
    )
    result = METHOD["run"](ctx, ARGS)
    assert result["error_code"] == "method_failed" and not result["files"]


@pytest.mark.parametrize(
    "kind",
    ["unrecorded", "missing", "corrupt", "receipt", "symlink", "hardlink", "fifo"],
)
def test_unsafe_or_unbound_table(case, kind):
    ctx, _ = case
    path = ctx.workspace / ARGS["table_path"]
    params = ARGS
    if kind == "receipt":
        (ctx.workspace / "receipts/analysis_calls.json").write_text("{")
    elif kind == "unrecorded":
        path.rename(path.with_name("unrecorded.parquet"))
        params = {**ARGS, "table_path": "tables/unrecorded.parquet"}
    else:
        path.unlink()
        training = ctx.workspace / ARGS["training_table_path"]
        if kind == "symlink":
            path.symlink_to(training)
        elif kind == "hardlink":
            path.hardlink_to(training)
        elif kind == "fifo":
            os.mkfifo(path)
        elif kind == "corrupt":
            path.write_bytes(b"truncated")
    result = METHOD["run"](ctx, params)
    assert result["error_code"] == "method_failed" and not result["files"]
