"""Synthetic aggregate-only parity and disclosure tests for X156-V."""

import json
import os
from datetime import date
from pathlib import Path

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_figure_file, guard_output
from easyicu.pi_engine.methods_ext import m_v_meta_analysis as meta
from easyicu.pi_engine.receipts import dispatch_recorded

REFERENCE = Path(__file__).with_name("fixtures") / "x156" / "v_reference.json"


@pytest.fixture
def ctx(tmp_path):
    config = EngineConfig(engine="pi")
    return ToolContext(
        "synthetic", "synthetic", tmp_path, {}, config, tmp_path / "guard.log"
    )


def fixture(case="ratio"):
    return json.loads(REFERENCE.read_bytes())[case]


def guarded(ctx, params):
    raw = meta.METHODS[0]["run"](ctx, params)
    projected, decision = guard_output(raw.model_dump(), ctx)
    assert decision == "passed"
    return projected


def assert_pool(actual, expected):
    weights = actual["weights"]["rows"]
    assert actual["databases_pooled"] == expected["n_databases"]
    # Deterministic legacy parity at rel 1e-6, abs 1e-9 near zero.
    assert [row[1] for row in weights] == pytest.approx(
        expected["weights"], rel=1e-6, abs=1e-9
    )
    for key, value in expected.items():
        if key in {"weights", "n_databases"}:
            continue
        comparison = (
            pytest.approx(value, rel=1e-6, abs=1e-9) if type(value) is float else value
        )
        assert actual[key] == comparison, key


@pytest.mark.parametrize("case", ["ratio", "difference"])
def test_legacy_parity_and_forest(ctx, case):
    legacy = fixture(case)
    params = meta.METHODS[0]["params_model"].model_validate(legacy["params"])
    result = guarded(ctx, params)
    assert result["status"] == "ok", result.get("error_code")
    data, expected = result["data"], legacy["output"]
    assert data["claim_ceiling"] == "analysis_only"
    assert data["analysis_scale"] == expected["analysis_scale"]
    assert data["exclusions"]["rows"] == [
        [r["database"], r["reason_code"]] for r in expected["excluded"]
    ]
    assert [r["n"] for r in data["included"]] == [80, 130, 100]
    labels = [r["database"] for r in expected["included"]]
    assert [r["database"] for r in data["included"]] == labels
    for model in ("fixed", "random", "dl_sensitivity"):
        assert_pool(data[model], expected[model])
        assert [row[0] for row in data[model]["weights"]["rows"]] == labels
    for row, reference in zip(
        data["leave_one_out"].values(), expected["leave_one_out"], strict=True
    ):
        assert row["omitted_database"] == reference["omitted_database"]
        assert_pool(row["random"], reference["random"])
    forest = ctx.workspace / result["files"][0]
    assert guard_figure_file(forest)[1] == "passed"
    svg = forest.read_bytes()
    assert all(
        label.encode() in svg
        for label in (*labels, "Pooled REML", "Prediction interval")
    )
    assert b"south-icu" not in svg
    assert "sha256" not in json.dumps(data)


def test_small_cell_never_enters_pool_or_figure(ctx):
    params = fixture()["params"]
    small = params["rows"].pop()
    small["n"] = 9  # Rounds up to ten, so eligibility must use the original n.
    baseline = guarded(ctx, params)["data"]
    result = guarded(ctx, {**params, "rows": [small, *params["rows"]]})
    assert result["status"] == "ok"
    data = result["data"]
    assert [small["database"], "small_cell"] in data["exclusions"]["rows"]
    for key in ("fixed", "random", "dl_sensitivity", "included", "leave_one_out"):
        assert data[key] == baseline[key]
    assert all(
        r["reason_code"] == "insufficient_databases"
        for r in data["leave_one_out"].values()
    )
    assert data["random"]["prediction_low"] is None
    forest = ctx.workspace / result["files"][0]
    assert guard_figure_file(forest)[1] == "passed"
    assert small["database"].encode() not in forest.read_bytes()


@pytest.mark.parametrize("params", [None, {}, '{"rows": [', {"rows": []}])
def test_malformed_params_are_typed(ctx, params):
    assert guarded(ctx, params)["error_code"] == "invalid_arguments"
    assert not (ctx.workspace / "figures").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("database", " "),
        ("database", "stay_id"),
        ("database", "site-2024-03-15"),
        ("database", "record-123456"),
        ("database", "sk-synthetic123456789abc"),
        ("n", 22.0),
        ("n", True),
        ("n", date(2024, 3, 15)),
        ("estimate", 1700000000.0),
        ("standard_error", float("nan")),
        ("gate_passed", "true"),
        ("subject_id", 123456),
    ],
)
def test_unsafe_aggregate_inputs_create_no_artifacts(ctx, field, value):
    params = fixture()["params"]
    row = params["rows"][1]
    row[field] = value
    if field == "estimate":
        row["ci_high"] = value + 1
    assert guarded(ctx, params)["status"] == "error"
    assert not (ctx.workspace / "figures").exists()


def test_partial_results_and_independence(ctx):
    params = fixture()["params"]
    changed, first, second, third = params["rows"]
    omitted = {**first, "database": "failed", "gate_passed": False}
    partial = {"database": "partial", "gate_passed": True}
    result = guarded(
        ctx, {**params, "rows": [changed, partial, omitted, second, third]}
    )
    assert result["data"]["exclusions"]["rows"] == [
        ["south-icu", "changed_estimand"],
        ["partial", "sample_size_unavailable"],
        ["failed", "result_gate_failed"],
    ]
    for duplicate in (
        {**first, "database": "MIMIC-IV"},
        {**first, "database": "different", "source_sha256": third["source_sha256"]},
    ):
        rows = [duplicate, {**second, "database": " miiv "}, third]
        error = guarded(ctx, {**params, "rows": rows})
        assert error["error_code"] == "database_sources_not_independent"
        assert not error["files"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX hostile path fixtures")
@pytest.mark.parametrize("kind", ["symlink", "fifo", "hardlink"])
def test_forest_publication_cannot_write_through_hostile_paths(ctx, monkeypatch, kind):
    target = ctx.workspace / "target"
    target.mkdir()
    marker = target / "marker"
    marker.write_bytes(b"synthetic marker")
    figures = ctx.workspace / "figures"
    if kind == "symlink":
        figures.symlink_to(target, target_is_directory=True)
    else:
        figures.mkdir()
        monkeypatch.setattr(meta, "_token", lambda _: "synthetic")
        path = figures / "meta_analysis_forest_synthetic.svg"
        if kind == "fifo":
            os.mkfifo(path)
        else:
            os.link(marker, path)
    result = guarded(ctx, fixture()["params"])
    assert list(target.iterdir()) == [marker]
    assert marker.read_bytes() == b"synthetic marker"
    if kind == "symlink":
        assert result["error_code"] == "meta_analysis_artifact_unavailable"
    else:
        assert guard_figure_file(ctx.workspace / result["files"][0])[1] == "passed"


def test_registered_dispatch(ctx):
    declaration = meta.METHODS[0]
    args = dict(method=declaration["key"], params=fixture()["params"])
    answer = dispatch_recorded("pe_methods_ext", args, ctx)
    assert (answer["status"], answer["guard"]) == ("ok", "passed")
    assert answer["data"]["random"]["databases_pooled"] == 3
    invalid = dispatch_recorded("pe_methods_ext", {**args, "params": None}, ctx)
    assert invalid["error_code"] == "pe_invalid_arguments"
