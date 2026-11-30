"""Legacy parity on synthetic panels, through the real PI disclosure guard."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext import m_p_longitudinal as port
from easyicu.pi_engine.methods_ext.m_p_longitudinal import METHODS

REF = Path(__file__).parent / "fixtures" / "x156" / "p_reference.json"
MIXED, GEE, GROWTH = METHODS
TABLE = "tables/panel.parquet"
COVARIATE = "Baseline severity-score"
DESIGN = {
    "table_path": TABLE,
    "identity_column": "subject_id",
    "time_column": "elapsed",
    "outcome_column": "response",
    "time_unit": "hours",
    "window_start": 0,
    "window_end": 6,
    "bin_width": 1,
    "aggregation": "mean",
    "covariates": [COVARIATE],
}
CASES = {
    "mixed": (MIXED, {"ci_level": 0.9}),
    "growth": (GROWTH, {}),
    "spline_growth_days": (
        GROWTH,
        {"spline_knots": [2, 4], "time_unit": "days", "reml": False},
    ),
    "gee_binomial": (
        GEE,
        {
            "family": "binomial",
            "cov_struct": "exchangeable",
            "outcome_column": "response_binary",
            "aggregation": "last",
        },
    ),
    "gee_ar1": (
        GEE,
        {"family": "gaussian", "cov_struct": "ar1", "outcome_column": "marginal"},
    ),
    "gee_independence": (
        GEE,
        {"family": "gaussian", "cov_struct": "independence", "covariates": []},
    ),
}


def synthetic_panel():
    rng = np.random.default_rng(60724)
    units, times = 47, 8
    elapsed = np.tile([0, 1, 1.25, 2, 3, 4, 5, 6], units)
    # Include a second measurement in one bin and an observation at the closed right edge.
    intercept = np.repeat(rng.normal(0, 1.4, units), times)
    slope = np.repeat(rng.normal(0, 0.24, units), times)
    baseline = np.repeat(rng.normal(size=units), times)
    noise = rng.normal(0, 0.5, (units, times))
    for index in range(1, times):
        noise[:, index] += 0.45 * noise[:, index - 1]
    response = 2 + intercept + (0.5 + slope) * elapsed + 0.8 * baseline + noise.ravel()
    probability = 1 / (1 + np.exp(-(0.14 * elapsed - 0.4 * baseline + 0.4 * intercept)))
    binary = rng.binomial(1, probability).astype(bool)
    return pd.DataFrame(
        {
            "subject_id": np.repeat(np.arange(units) + 900000, times),
            "elapsed": elapsed,
            "response": response,
            "response_binary": binary,
            "marginal": 2 + 0.5 * elapsed + 0.8 * baseline + noise.ravel(),
            COVARIATE: baseline,
        }
    )


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "tables").mkdir()
    config = EngineConfig(engine="pi")
    return ToolContext(
        "synthetic", "longitudinal", tmp_path, {}, config, tmp_path / "guard.jsonl"
    )


def _call(ctx, method, frame, **params):
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    return method["run"](ctx, DESIGN | params)


def _assert_guarded(ctx, result):
    projected, verdict = guard_output(result, ctx)
    assert verdict == "passed"
    assert projected["data"] == result["data"]


@pytest.mark.parametrize("case", CASES)
def test_legacy_reference(ctx, case):
    method, options = CASES[case]
    expected = json.loads(REF.read_text(encoding="utf-8"))[case]
    frame = synthetic_panel().sample(frac=1, random_state=111).reset_index(drop=True)
    result = _call(ctx, method, frame, **options)
    assert result["status"] == "ok", result
    _assert_guarded(ctx, result)
    data = result["data"]
    assert data["claim_ceiling"] == "analysis_only"
    assert data["converged"] and "informative dropout" in data["limitation"]
    effects = list(data["effects"].values())
    assert len(effects) == len(expected["fit"]["coef"])
    design = DESIGN | options
    offset_terms = (
        ["offset"]
        if not design.get("spline_knots")
        else ["spline_1", "spline_2", "spline_3"]
    )
    assert [effect["term"] for effect in effects] == [
        "const",
        *offset_terms,
        *design["covariates"],
    ]
    # Deterministic fits and profiles use rel=1e-6, with abs=1e-8 near zero.
    for output, legacy in {
        "estimate": "coef",
        "se": "se",
        "z": "z",
        "p_value": "p",
        "ci_low": "ci_low",
        "ci_high": "ci_high",
    }.items():
        assert [effect[output] for effect in effects] == pytest.approx(
            expected["fit"][legacy], rel=1e-6, abs=1e-8
        )
    for key, value in data["diagnostics"].items():
        if key != "qic_comparison":
            assert value == (
                pytest.approx(expected["fit"][key], rel=1e-6, abs=1e-8)
                if isinstance(value, float)
                else expected["fit"][key]
            )
    assert data["n_obs"] == round(expected["fit"]["n_obs"] / 10) * 10
    assert data["n_units"] == 50
    assert len(data["observed_profile"]) == len(expected["profile"])
    for profile, reference in zip(
        data["observed_profile"].values(), expected["profile"]
    ):
        assert profile[f"offset_{design['time_unit']}"] == reference["offset"]
        assert profile["n"] == 50
        for stat in ("mean", "sd"):
            assert profile[stat] == pytest.approx(reference[stat], rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("method", METHODS, ids=lambda method: method["hub_keys"][0])
def test_small_independent_cohort_cannot_release_fit(ctx, method):
    frame = synthetic_panel().iloc[:49]
    options = (
        {"family": "gaussian", "cov_struct": "independence"} if method is GEE else {}
    )
    result = _call(ctx, method, frame, **options)
    assert (result["status"], result["error_code"], result["data"]) == (
        "error",
        "small_cell",
        {},
    )
    _assert_guarded(ctx, result)


def test_sparse_profile_withholds_complement(ctx):
    frame = synthetic_panel()
    last = frame["elapsed"].ge(5)
    uses_last_bin = frame["subject_id"].isin(frame["subject_id"].unique()[:7])
    result = _call(ctx, MIXED, frame.loc[~last | uses_last_bin])
    assert result["status"] == "ok"
    _assert_guarded(ctx, result)
    assert "bin_6" not in result["data"]["observed_profile"]
    assert result["data"]["n_obs"] is None


def test_sparse_binomial_profile_and_rare_predictor(ctx):
    frame = synthetic_panel()
    last = frame["elapsed"].ge(5)
    rare = frame["subject_id"].isin(frame["subject_id"].unique()[:4])
    frame.loc[last, "response_binary"] = rare[last]
    method, options = CASES["gee_binomial"]
    result = _call(ctx, method, frame, **options)
    assert result["status"] == "ok"
    _assert_guarded(ctx, result)
    assert "bin_6" not in result["data"]["observed_profile"]
    assert result["data"]["n_obs"] is None
    frame[COVARIATE] = rare.astype(int)
    assert _call(ctx, method, frame, **options)["error_code"] == "small_cell"


@pytest.mark.parametrize("method", METHODS, ids=lambda method: method["hub_keys"][0])
@pytest.mark.parametrize(
    "invalid", [None, {}, {"time_column": " "}, {"extra": "unexpected"}]
)
def test_typed_wire_errors(ctx, method, invalid):
    if invalid:
        options = {"family": "gaussian", "cov_struct": "ar1"} if method is GEE else {}
        invalid = DESIGN | options | invalid
    result = method["run"](ctx, invalid)
    assert result["error_code"] == "pe_invalid_arguments"
    _assert_guarded(ctx, result)


@pytest.mark.parametrize(
    "override",
    [
        {"window_start": 7},
        {"bin_width": 0},
        {"window_end": 4.5},
        {"spline_knots": [3, 2]},
        {"spline_knots": [2, 2]},
        {"ci_level": True},
    ],
)
def test_invalid_grid_precedes_file_read(ctx, override):
    result = MIXED["run"](ctx, DESIGN | override)
    assert result["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize(
    "override",
    [
        {"covariates": ["elapsed"]},
        {"covariates": [COVARIATE, COVARIATE]},
        {"outcome_column": "icu_death"},
        {"identity_column": "discharge_time"},
        {"outcome_column": "patientId"},
        {"outcome_column": "2010-01-01", "time_column": "charttime"},
        {"outcome_column": "Bearer synthetic-token-1234"},
        {"table_path": "tables/../panel.parquet"},
    ],
)
def test_forbidden_or_duplicate_roles(ctx, override, monkeypatch):
    def unexpected_open(*args):
        pytest.fail("A forbidden selector opened the workspace table directory")

    monkeypatch.setattr(port, "SecureDirectory", unexpected_open)
    assert MIXED["run"](ctx, DESIGN | override)["error_code"] == "invalid_panel"


@pytest.mark.parametrize(
    "kind", ["missing", "truncated", "symlink", "hardlink", "fifo"]
)
def test_only_regular_run_local_table(ctx, kind):
    target = ctx.workspace / TABLE
    outside = ctx.workspace.parent / "synthetic.parquet"
    if kind == "truncated":
        target.write_bytes(b"PAR1")
    if kind in {"symlink", "hardlink"}:
        synthetic_panel().to_parquet(outside, index=False)
        if kind == "symlink":
            target.symlink_to(outside)
        else:
            os.link(outside, target)
    if kind == "fifo":
        os.mkfifo(target)
    assert MIXED["run"](ctx, DESIGN)["error_code"] == "invalid_panel"


@pytest.mark.parametrize(
    "kind",
    [
        "bool_id",
        "fractional_id",
        "blank_id",
        "missing_id",
        "bool_time",
        "datetime",
        "epoch",
        "static",
    ],
)
def test_invalid_coordinates_and_covariates(ctx, kind):
    frame = synthetic_panel()
    if kind == "bool_id":
        frame["subject_id"] = True
    elif kind == "fractional_id":
        frame["subject_id"] += 0.5
    elif kind == "blank_id":
        frame["subject_id"] = " "
    elif kind == "missing_id":
        frame.loc[0, "subject_id"] = np.nan
    elif kind == "bool_time":
        frame["elapsed"] = True
    elif kind == "datetime":
        frame["elapsed"] = pd.Timestamp("2010-01-01")
    elif kind == "epoch":
        frame["elapsed"] += 1_000_000_000
    else:
        frame.loc[0, COVARIATE] = 999
    assert _call(ctx, MIXED, frame)["error_code"] == "invalid_panel"


def test_integral_float_identity_can_fit(ctx):
    frame = synthetic_panel()
    frame["subject_id"] = frame["subject_id"].astype(float)
    result = _call(ctx, MIXED, frame)
    assert result["status"] == "ok"
    _assert_guarded(ctx, result)


def test_empty_and_missing_observations_are_not_zero(ctx):
    frame = synthetic_panel()
    assert _call(ctx, MIXED, frame.iloc[:0])["error_code"] == "small_cell"
    frame["response"] = np.nan
    assert _call(ctx, MIXED, frame)["error_code"] == "small_cell"


def test_gee_ar1_rejects_missing_interior_bin(ctx):
    frame = synthetic_panel()
    group = frame["subject_id"].eq(frame["subject_id"].iloc[0])
    frame.loc[group & frame["elapsed"].eq(3), "marginal"] = np.nan
    method, params = CASES["gee_ar1"]
    assert _call(ctx, method, frame, **params)["error_code"] == "method_failed"


def test_growth_requires_repeat_within_each_unit(ctx):
    frame = synthetic_panel()
    group = frame["subject_id"].eq(frame["subject_id"].iloc[0])
    frame.loc[group & frame["elapsed"].gt(0), "response"] = np.nan
    assert _call(ctx, GROWTH, frame)["error_code"] == "method_failed"
