"""Synthetic legacy parity and public guard tests for X156-R."""

from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext.m_x156r_sensitivity import METHODS

PORTS = {entry["key"]: entry["run"] for entry in METHODS}
REF_PATH = Path(__file__).parent / "fixtures/x156/x156r_reference.json"
TABLE = "tables/cohort.parquet"
SUBSET = "tables/subset.parquet"
EFFECTS = [
    dict(estimate=2.1, ci=(1.2, 3.5), estimate_type="rr"),
    dict(estimate=0.55, ci=(0.31, 0.8), estimate_type="hr"),
    dict(estimate=3.4, ci=(0.88, 4.6), estimate_type="or", baseline_prevalence=0.27),
    dict(estimate=0.6, ci=(0.4, 1.3), estimate_type="rr"),
    dict(estimate=0.78, ci=(0.6, 0.9), estimate_type="or", baseline_prevalence=0.43),
    dict(estimate=1.5, estimate_type="hr"),
]
CONTROL = dict(table_path=TABLE, predictor="exposure", outcome="control")
MEDIATION = dict(
    table_path=TABLE,
    exposure="exposure",
    mediator="mediator",
    outcome="response",
    covariates=["baseline"],
    n_bootstrap=30,
    ci_level=0.9,
    random_state=7,
    assume_no_interaction=True,
    assume_sequential_ignorability=True,
)


def panel(estimate_type="linear"):
    return dict(
        exposure="exposure",
        outcome="response" if estimate_type == "linear" else "control",
        estimate_type=estimate_type,
        primary=dict(table_path=TABLE, covariates=["baseline"]),
        variants=[
            dict(axis="adjustment", table_path=TABLE),
            dict(axis="cohort", table_path=SUBSET, covariates=["baseline"]),
            dict(
                axis="adjustment",
                table_path=TABLE,
                covariates=["baseline", "alternate"],
            ),
        ],
    )


def synthetic_frame():
    rng = np.random.default_rng(156)
    n = 347
    baseline, alternate, noise = rng.normal(size=(3, n))
    exposure = rng.normal(size=n) + 0.4 * baseline
    mediator = 0.7 * exposure + 0.4 * baseline + rng.normal(size=n)
    response = 0.5 * exposure + 0.8 * mediator + 0.4 * baseline + noise
    control = rng.binomial(1, expit(0.6 * exposure + 0.4 * baseline))
    binary = rng.binomial(
        1, expit(-0.2 + 0.25 * exposure + 0.55 * mediator + 0.3 * baseline)
    )
    frame = pd.DataFrame(
        dict(
            exposure=exposure,
            mediator=mediator,
            response=response,
            control=control,
            binary=binary,
            baseline=baseline,
            alternate=alternate,
        )
    )
    frame.loc[0, "control"] = np.nan
    return frame


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "tables").mkdir()
    frame = synthetic_frame()
    frame.to_parquet(tmp_path / TABLE, index=False)
    frame.iloc[:263].to_parquet(tmp_path / SUBSET, index=False)
    return ToolContext(
        "x156r",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


@pytest.fixture(scope="module")
def reference():
    return json.loads(REF_PATH.read_text())


def guarded(ctx, key, args):
    raw = PORTS[key](ctx, args)
    result, decision = guard_output(raw, ctx)
    assert decision == "passed"
    assert result == raw
    return result


def data(ctx, key, args):
    result = guarded(ctx, key, args)
    assert result["status"] == "ok"
    assert result["data"]["claim_ceiling"] == "analysis_only"
    return result["data"]


def approx(value):
    # All estimators are deterministic here. Absolute tolerance covers near-zero outputs.
    return pytest.approx(value, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("index", range(len(EFFECTS)))
def test_evalue_legacy_parity(workspace, reference, index):
    args = EFFECTS[index]
    got = data(workspace, "evalue", args)
    expected = reference["evalue"][index]
    for key in ("estimate", "e_value", "e_value_lower_bound"):
        assert got[key] == approx(expected[key])
    assert got["estimate_type"] == expected["estimate_type"]


@pytest.mark.parametrize("kind", ["linear", "or"])
def test_panel_legacy_parity(workspace, reference, kind):
    got = data(workspace, "robustness_panel", panel(kind))
    expected = reference["robustness_panel"][kind]
    assert got["variants_fitted"] == expected["n_variants"]
    for key in ("range_low", "range_high"):
        assert got[key] == approx(expected[key])
    assert got["worst_by_axis"] == approx(expected["worst_by_axis"])
    for actual, old in zip(
        [got["primary"], *got["variants"]], expected["rows"], strict=True
    ):
        assert actual["n"] == ((old["n"] + 5) // 10) * 10
        assert actual["estimate"] == approx(old["point_estimate"])
        assert actual["ci_low"] == approx(old["ci_low"])
        assert actual["ci_high"] == approx(old["ci_high"])


def test_negative_control_legacy_parity(workspace, reference):
    got = data(workspace, "negative_control", CONTROL)
    expected = reference["negative_control"]
    assert got["n"] == ((expected["n_used"] + 5) // 10) * 10
    assert got["estimate"] == approx(expected["estimate"])
    assert (got["ci_low"], got["ci_high"]) == approx(expected["ci"])
    assert got["p_value"] == approx(expected["p_value"])
    assert got["significant_at_005"] is expected["significant_at_005"]


@pytest.mark.parametrize("kind", ["linear", "binary"])
def test_mediation_legacy_parity(workspace, reference, kind):
    args = dict(MEDIATION, outcome_type=kind)
    if kind == "binary":
        args["outcome"] = "binary"
    got = data(workspace, "mediation", args)
    expected = reference["mediation"][kind]
    for key in (
        "nde",
        "nie",
        "total_effect",
        "coef_a",
        "coef_b",
        "coef_c_prime",
        "prop_mediated",
        "interaction_p_value",
        "ci_level",
    ):
        assert got[key] == approx(expected[key])
    for key in ("nde", "nie", "total"):
        interval = got[key + "_interval"]
        assert (interval["lower"], interval["upper"]) == approx(expected["ci_" + key])
        assert interval["se"] == approx(expected["se_" + key])
    assert got["n"] == ((expected["n"] + 5) // 10) * 10
    assert got["successful_replicates"] == expected["n_successful"]
    assert got["effect_scale"] == (
        "log_odds_approximation" if kind == "binary" else "outcome_units"
    )


@pytest.mark.parametrize("key", PORTS)
@pytest.mark.parametrize("args", [None, {}, [], {"unexpected": "value"}])
def test_malformed_inputs(workspace, key, args):
    result = guarded(workspace, key, args)
    assert result["status"] == "error"
    assert result["error_code"] == "pe_invalid_arguments"
    assert result["data"] == {}


@pytest.mark.parametrize(
    "key,args",
    [
        ("evalue", dict(estimate=2, estimate_type="or")),
        ("evalue", dict(estimate=2, estimate_type="rr", ci=[3, 1])),
        ("evalue", dict(estimate=2, estimate_type="rr", ci=[1])),
        ("evalue", dict(estimate=float("nan"), estimate_type="hr")),
        ("evalue", dict(estimate=True, estimate_type="hr")),
        ("robustness_panel", dict(panel(), variants=[])),
        (
            "robustness_panel",
            dict(panel(), variants=[dict(axis="adjustment", **panel()["primary"])]),
        ),
        ("robustness_panel", dict(panel(), variants=[panel()["variants"][0]] * 2)),
        (
            "robustness_panel",
            dict(panel(), variants=[dict(panel()["variants"][1], axis="adjustment")]),
        ),
        ("negative_control", dict(CONTROL, predictor="  ")),
        ("negative_control", dict(CONTROL, table_path="tables/../cohort.parquet")),
        ("mediation", dict(MEDIATION, assume_no_interaction=1)),
        ("mediation", dict(MEDIATION, assume_sequential_ignorability=False)),
    ],
)
def test_invalid_declarations(workspace, key, args):
    assert guarded(workspace, key, args)["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize("kind", ["empty", "small", "sparse"])
def test_disclosure_support(workspace, kind):
    frame = synthetic_frame()
    if kind == "sparse":
        frame["control"] = 0
        frame.loc[:7, "control"] = 1
    else:
        frame = frame.iloc[: 0 if kind == "empty" else 8]
    frame.to_parquet(workspace.workspace / TABLE, index=False)
    binary_args = dict(MEDIATION, outcome_type="binary", outcome="control")
    for key, args in [
        ("negative_control", CONTROL),
        ("mediation", binary_args),
        ("robustness_panel", panel("or")),
    ]:
        result = guarded(workspace, key, args)
        assert result["error_code"] == "method_small_cell"
        assert result["data"] == {}


def test_panel_withholds_sparse_variant_and_its_statistics(workspace):
    synthetic_frame().iloc[:8].to_parquet(workspace.workspace / SUBSET, index=False)
    args = panel()
    args["variants"] = [args["variants"][1]]
    got = data(workspace, "robustness_panel", args)
    assert got["variants"] == [dict(axis="cohort", n=None, status="withheld")]
    assert got["range_low"] is got["range_high"] is None
    assert got["variants_fitted"] == 0
    assert got["worst_by_axis"] == {}


def test_custom_disclosure_threshold(workspace):
    workspace = replace(workspace, config=EngineConfig(engine="pi", min_cell=348))
    assert (
        guarded(workspace, "negative_control", CONTROL)["error_code"]
        == "method_small_cell"
    )


@pytest.mark.parametrize("kind", ["missing", "corrupt", "symlink", "fifo", "hardlink"])
def test_invalid_workspace_table(workspace, kind):
    table = workspace.workspace / "tables/invalid.parquet"
    target = workspace.workspace / TABLE
    if kind == "corrupt":
        table.write_bytes(b"PAR1")
    elif kind == "symlink":
        table.symlink_to(target)
    elif kind == "fifo":
        os.mkfifo(table)
    elif kind == "hardlink":
        table.hardlink_to(target)
    result = guarded(
        workspace,
        "negative_control",
        dict(CONTROL, table_path="tables/invalid.parquet"),
    )
    assert result["error_code"] == "method_failed"
    assert not ({"estimate", "n", "ci"} & result["data"].keys())


@pytest.mark.parametrize(
    "problem", ["id_role", "datetime", "nonbinary", "duplicate_role", "unknown_column"]
)
def test_invalid_table_roles_and_types(workspace, problem):
    args = CONTROL.copy()
    frame = synthetic_frame()
    if problem == "id_role":
        frame["subject_id"] = np.arange(len(frame))
        args["predictor"] = "subject_id"
    elif problem == "datetime":
        frame["exposure"] = pd.date_range("2020-01-01", periods=len(frame))
    elif problem == "nonbinary":
        frame["control"] *= 2
    elif problem == "duplicate_role":
        args["predictor"] = args["outcome"]
    else:
        args["predictor"] = "missing"
    frame.to_parquet(workspace.workspace / TABLE, index=False)
    assert guarded(workspace, "negative_control", args)["error_code"] == "method_failed"


def test_valid_binary_and_float_columns(workspace):
    frame = synthetic_frame().dropna(subset=["control"])
    frame["control"] = frame["control"].astype(bool)
    frame.to_parquet(workspace.workspace / TABLE, index=False)
    assert data(workspace, "negative_control", CONTROL)["n"] == 350


def test_negative_control_refuses_small_but_balanced_sample(workspace):
    frame = synthetic_frame()
    rows = pd.concat([frame[frame.control.eq(level)].iloc[:14] for level in (0, 1)])
    rows.to_parquet(workspace.workspace / TABLE, index=False)
    assert (
        guarded(workspace, "negative_control", CONTROL)["error_code"] == "method_failed"
    )


def test_mediation_rejects_interaction(workspace):
    frame = synthetic_frame()
    frame["response"] += 5 * frame["exposure"] * frame["mediator"]
    frame.to_parquet(workspace.workspace / TABLE, index=False)
    result = guarded(workspace, "mediation", MEDIATION)
    assert result["error_code"] == "method_failed"
    assert result["summary"] == "The interaction screen rejects the product method."
    assert result["data"] == {}
