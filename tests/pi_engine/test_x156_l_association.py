"""Synthetic legacy parity through the native builder and real output guard."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext.m_l_association import METHODS
from easyicu.pi_engine.receipts import (
    dispatch_recorded,
    read_analysis,
    read_population_context,
)

REFERENCE = Path(__file__).parent / "fixtures/x156/l_reference.json"
METHOD = {item["key"]: item for item in METHODS}
WINDOW = {"start_hours": 0, "end_hours": 12}
LANDMARK = "landmark_categorical_association"


def synthetic_rows():
    rng = np.random.default_rng(156)
    size = 762
    level = np.tile([0.0, 1.0, 2.0], size // 3)
    dose = rng.uniform(-2.6, 2.6, size)
    adjust = rng.normal(size=size)
    binary = rng.integers(0, 2, size).astype(bool)
    flag = rng.random(size) < expit(
        -1 + 0.6 * level - 0.3 * dose + 0.3 * dose**2 + 0.35 * adjust
    )
    frame = pd.DataFrame(
        {
            "hr": level,
            "lact": dose,
            "age": adjust,
            "sex": binary,
            "map": flag.astype(float),
            "temp": 0.4 * dose + dose**2 + 0.6 * adjust + rng.normal(size=size),
            "observed": np.where(np.arange(size) % 5 == 0, 12, 36),
            "event_clock": np.where(
                flag, np.where(np.arange(size) % 7 == 0, 12, 24), np.nan
            ),
        },
        index=pd.RangeIndex(size, name="stay_id"),
    )
    frame.loc[:4, "hr"] = np.nan
    frame.loc[5:9, "map"] = np.nan
    frame.loc[10:14, "age"] = np.nan
    return frame


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    frame = synthetic_rows()
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *_: (frame.index.to_list(), {"source_icu_stays": {"n": len(frame)}}),
    )

    def load(column, database, source, id_col, selected, **kwargs):
        return frame.loc[selected, [column.key]].reset_index(), None

    def landmark(table, flow, database, source, id_col, stays, hours):
        clocks = frame.loc[stays]
        alive = clocks["event_clock"].isna() | clocks["event_clock"].gt(hours)
        eligible = table.loc[(alive & clocks["observed"].gt(hours)).to_numpy()]
        flow["landmark"] = {"n": len(eligible), "excluded": len(table) - len(eligible)}
        return eligible, None

    # Register the synthetic outcome producers at the boundary, before the real build.
    monkeypatch.setattr(tools_data, "_OUTCOMES", (*tools_data._OUTCOMES, "map", "temp"))
    monkeypatch.setattr(tools_data, "_load_column", load)
    monkeypatch.setattr(tools_data, "_landmark_cohort", landmark)
    return ctx, frame


def build(cohort, *, landmark=False, name="synthetic", grouped=False, hours=12):
    ctx, _ = cohort
    concepts = [
        {"key": key, "window": WINDOW, "aggregation": "mean"} for key in ("hr", "lact")
    ] + [{"key": "age"}, {"key": "sex"}]
    result = dispatch_recorded(
        "pe_data_build_table",
        {
            "name": name,
            "concepts": concepts,
            "outcomes": ["map", "temp"],
            **({"landmark_hours": hours} if landmark else {}),
            **({"include_patient_key": True} if grouped else {}),
        },
        ctx,
    )
    assert result["status"] == "ok", result.get("error_code")
    return f"tables/{name}.parquet"


def arguments(key, path="tables/synthetic.parquet"):
    spline = "spline" in key
    landmark = key.startswith("landmark")
    params = {
        "table_path": path,
        "outcome": "temp" if key == "rcs_spline" else "map",
        "estimator": "linear" if key == "rcs_spline" else "logistic",
        "exposure": {"column": "lact"}
        if spline
        else {"column": "hr", "levels": [0, 1.0, 2], "reference": 1},
        "adjust": [
            {"column": "age"},
            {"column": "sex", "levels": [False, True], "reference": False},
        ],
        "missing": "complete_case",
        "reviewed": True,
    }
    if spline:
        params.update(
            knots=[-1.5, 0, 1.5], reference_value=0, grid=[-1.5, -0.75, 0, 0.75, 1.5]
        )
    else:
        params["primary_level"] = 2.0
    if landmark:
        params.update(landmark_hours=12, exposure_window=(0, 12))
    return params


def run(ctx, key, params):
    result, guard = guard_output(METHOD[key]["run"](ctx, params), ctx)
    assert guard == "passed", result.get("error_code")
    return result


@pytest.mark.parametrize("key", METHOD)
def test_legacy_parity(cohort, key):
    ctx, _ = cohort
    path = build(cohort, landmark=key.startswith("landmark"))
    result = run(ctx, key, arguments(key, path))
    assert result["status"] == "ok", result.get("error_code")
    data = result["data"]
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))[key]
    assert data["claim_ceiling"] == "analysis_only"
    # Deterministic fits permit a relative tolerance of 1e-6 and floor of 1e-9.
    if "spline" in key:
        assert data["n"] == ref["n"]
        assert data["tables"][0]["columns"] == [
            "exposure_value",
            "estimate",
            "ci_low",
            "ci_high",
        ]
        for row, expected in zip(data["tables"][0]["rows"], ref["curve"], strict=True):
            assert row == pytest.approx(expected, rel=1e-6, abs=1e-9)
        assert data["rcs_nonlinearity"]["p_value"] == pytest.approx(
            ref["p_value"], rel=1e-6, abs=1e-9
        )
    else:
        (figure,) = result["files"]
        assert (ctx.workspace / figure).read_bytes().startswith(b"\x89PNG")
        assert data["primary_contrast"] == "Level 3 versus level 2"
        terms = {
            term["label"]: term
            for term in data["estimates"]
            if key != LANDMARK or term["measure"] != "proportion"
        }
        assert len(terms) == len(ref["terms"])
        for label, expected in ref["terms"].items():
            term = terms[label]
            assert term["n"] == ref["n"]
            assert term["events"] == ref["events"]
            assert [
                term[field] for field in ("estimate", "ci_low", "ci_high")
            ] == pytest.approx(expected, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("key", METHOD)
@pytest.mark.parametrize("params", [None, {}, {"reviewed": False}])
def test_invalid_args(tmp_path, key, params):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    actual = None if params is None else (arguments(key) | params if params else {})
    assert run(ctx, key, actual)["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize(
    ("key", "update"),
    [
        ("adjusted_association", {"exposure": {"column": " "}}),
        ("adjusted_association", {"adjust": [{"column": "hr"}]}),
        ("adjusted_association", {"primary_level": 1}),
        (
            "ordinal_trend",
            {"exposure": {"column": "hr", "levels": [0, 1, 1.0], "reference": 0}},
        ),
        (
            "ordinal_trend",
            {"exposure": {"column": "hr", "levels": [0, 2], "reference": 0}},
        ),
        ("landmark_categorical_association", {"exposure_window": [0, 13]}),
        ("landmark_spline_dose_response", {"exposure_window": None}),
        ("rcs_spline", {"knots": [0, -1.5, 1.5]}),
        ("rcs_spline", {"grid": [0, 0, 1]}),
        ("rcs_spline", {"reference_value": 3}),
    ],
)
def test_incomplete_or_inconsistent_review(cohort, key, update):
    ctx, _ = cohort
    assert (
        run(ctx, key, arguments(key) | update)["error_code"] == "pe_invalid_arguments"
    )


@pytest.mark.parametrize(
    "key", ("adjusted_association", "ordinal_trend", "landmark_categorical_association")
)
def test_sparse_complement_withholds_all_contrasts(cohort, key):
    ctx, frame = cohort
    # One small nonevent cell, even though this level and both outcome classes are large.
    mask = frame["hr"].eq(2) & frame["map"].eq(0)
    assert int(mask.sum()) > 10
    frame.loc[mask, "map"] = 1
    frame.loc[frame.index[mask][-5:], "map"] = 0
    path = build(cohort, landmark=key.startswith("landmark"))
    result = run(ctx, key, arguments(key, path))
    assert result["error_code"] == "method_small_cell"
    assert result["data"] == {} and result["files"] == []


@pytest.mark.parametrize("key", ("rcs_spline", "landmark_spline_dose_response"))
def test_spline_sparse_tail_is_withheld(cohort, key):
    ctx, frame = cohort
    frame["lact"] = frame["lact"].clip(-2, 1.4)
    frame.loc[frame.index[-4:], "lact"] = 2
    path = build(cohort, landmark=key.startswith("landmark"))
    assert run(ctx, key, arguments(key, path))["error_code"] == "method_small_cell"


def test_binding_fails_for_wrong_landmark_or_window(cohort):
    ctx, _ = cohort
    key = "landmark_categorical_association"
    admission = build(cohort, name="admission")
    landmark = build(cohort, landmark=True)
    assert (
        run(ctx, key, arguments(key, admission))["error_code"]
        == "method_risk_set_mismatch"
    )
    params = arguments(key, landmark) | {"exposure_window": [0, 8]}
    assert run(ctx, key, params)["error_code"] == "method_risk_set_mismatch"


def run_landmark(ctx, params):
    result = dispatch_recorded(
        "pe_methods_ext", {"method": LANDMARK, "params": params}, ctx
    )
    assert result["guard"] == "passed", result.get("error_code")
    return result


def install_grouping(ctx, frame, groups):
    pd.DataFrame({"stay_id": frame.index, "subject_id": groups}).to_parquet(
        ctx.workspace / "icustays.parquet", index=False
    )


def eligible_rows(frame):
    alive = frame["event_clock"].isna() | frame["event_clock"].gt(12)
    return frame.loc[alive & frame["observed"].gt(12)]


def risk_estimates(result):
    assert result["status"] == "ok", result.get("error_code")
    return [
        item for item in result["data"]["estimates"] if item["measure"] == "proportion"
    ]


def test_landmark_repeated_stays_use_reviewed_patient_covariance(cohort):
    from statsmodels.api import Logit, add_constant

    ctx, frame = cohort
    groups = pd.Series(np.arange(len(frame)) % 381, index=frame.index)
    install_grouping(ctx, frame, groups)
    path = build(cohort, landmark=True, grouped=True)
    params = arguments(LANDMARK, path) | {"repeated_stay_policy": "patient_cluster"}
    result = run_landmark(ctx, params)
    assert result["status"] == "ok", result.get("error_code")
    data = result["data"]
    assert data["repeated_stay_policy"] == "patient_cluster"
    assert data["variance_estimator"] == "cluster_robust"
    term = next(e for e in data["estimates"] if e["label"] == "Level 3 versus level 2")
    assert term["method"] == "logistic_patient_cluster"

    rows = eligible_rows(frame).dropna(subset=["hr", "map", "age", "sex"])
    design = add_constant(
        rows.assign(low=rows["hr"].eq(0), high=rows["hr"].eq(2))[
            ["low", "high", "age", "sex"]
        ].astype(float)
    )
    expected = Logit(rows["map"], design).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": groups.loc[rows.index]},
    )
    assert [term["estimate"], term["ci_low"], term["ci_high"]] == pytest.approx(
        np.exp([expected.params["high"], *expected.conf_int().loc["high"]])
    )
    receipt = next(
        call
        for call in read_analysis(ctx)["analyses"]
        if call["tool"] == "pe_methods_ext"
    )
    assert receipt["effective_arguments"]["params"] == json.loads(json.dumps(params))
    assert receipt["table"]["include_patient_key"] is True
    assert receipt["estimates"] == data["estimates"]
    assert "patient_key" not in json.dumps(data)


@pytest.mark.parametrize(
    "levels", [(2, 0.0, 1), ("2", "0", "1")], ids=["numeric", "text"]
)
def test_landmark_absolute_risks_use_declared_order_and_report_unknown(cohort, levels):
    from statsmodels.stats.proportion import proportion_confint

    ctx, frame = cohort
    frame.loc[:89, "hr"] = np.nan
    frame.loc[90:129, "age"] = np.nan
    path = build(cohort, landmark=True)
    params = arguments(LANDMARK, path) | {
        "repeated_stay_policy": "independent",
        "exposure": {"column": "hr", "levels": levels, "reference": levels[-1]},
        "primary_level": levels[0],
    }
    result = run_landmark(ctx, params)
    risks = risk_estimates(result)
    assert result["data"]["primary_contrast"] == "Level 1 versus level 3"
    assert [item["label"] for item in risks] == [
        "Level 1 absolute risk",
        "Level 2 absolute risk",
        "Level 3 absolute risk",
        "Unknown exposure",
    ]
    eligible = eligible_rows(frame).dropna(subset="map")
    for level, item in zip((2, 0, 1, None), risks, strict=True):
        mask = eligible["hr"].isna() if level is None else eligible["hr"].eq(level)
        outcome = eligible.loc[mask, "map"]
        n, events = len(outcome), int(outcome.sum())
        assert item["supported"] and item["method"] == "binomial_wilson"
        assert item["n"] == (n + 5) // 10 * 10
        assert item["events"] == (events + 5) // 10 * 10
        interval = proportion_confint(events, n, method="wilson")
        assert [item["estimate"], item["ci_low"], item["ci_high"]] == pytest.approx(
            [events / n, *interval]
        )


@pytest.mark.parametrize("field", ("reference", "primary_level"))
@pytest.mark.parametrize("binary", (False, True), ids=["multi_level", "binary"])
def test_landmark_normalizes_mixed_level_spelling(cohort, field, binary):
    ctx, frame = cohort
    if binary:
        frame["hr"] = frame["hr"].replace(2, 1)
    params = arguments(LANDMARK, build(cohort, landmark=True))
    params["exposure"]["levels"] = [0, 1, 2]
    if binary:
        params["exposure"].update(levels=[0, 1], reference=0)
        params["primary_level"] = 1
    control = run_landmark(ctx, params)
    assert control["status"] == "ok", control.get("error_code")
    target = params["exposure"] if field == "reference" else params
    target[field] = str(int(target[field]))
    mixed = run_landmark(ctx, params)
    assert mixed["status"] == "ok", mixed.get("error_code")
    for estimate in mixed["data"]["estimates"] + control["data"]["estimates"]:
        estimate["id"] = estimate["id"].removeprefix(estimate.pop("model_id") + "_")
    assert mixed["data"] == control["data"]


def test_landmark_binary_requires_distinct_levels_and_primary(cohort):
    ctx, frame = cohort
    frame["hr"] = frame["hr"].replace(2, 1)
    params = arguments(LANDMARK, build(cohort, landmark=True)) | {"primary_level": 0}
    params["exposure"].update(levels=[0, 1], reference="0")
    assert run_landmark(ctx, params)["error_code"] == "pe_invalid_arguments"
    params["exposure"]["levels"] = [0, "0"]
    params["primary_level"] = 1
    assert run_landmark(ctx, params)["error_code"] == "method_failed"
    assert read_analysis(ctx)["analyses"] == []


@pytest.mark.parametrize(
    "condition",
    ("sparse", "empty", "sparse_nonevents", "sparse_patients", "independent_patients"),
)
def test_landmark_withholds_unsupported_unknown_risk(cohort, condition):
    ctx, frame = cohort
    if condition == "empty":
        frame["hr"] = frame["hr"].fillna(1)
    grouped = condition.endswith("_patients")
    if condition == "sparse_nonevents" or grouped:
        frame.loc[:89, "hr"] = np.nan
    if condition == "sparse_nonevents":
        frame.loc[:89, "map"] = 1
        frame.loc[:4, "map"] = 0
    if grouped:
        groups = np.arange(len(frame))
        groups[:90] = 0
        install_grouping(ctx, frame, groups)
    path = build(cohort, landmark=True, grouped=grouped)
    params = arguments(LANDMARK, path)
    if condition == "sparse_patients":
        params["repeated_stay_policy"] = "patient_cluster"
    result = run_landmark(ctx, params)
    unknown = risk_estimates(result)[-1]
    if condition == "independent_patients":
        assert result["data"]["variance_estimator"] == "model_based"
    assert read_analysis(ctx)["analyses"][0]["estimates"][-1] == unknown
    assert unknown["label"] == "Unknown exposure"
    assert unknown["supported"] is False
    assert unknown["unsupported_reason"] == "small_cell"
    assert all(
        unknown[field] is None
        for field in ("n", "events", "estimate", "ci_low", "ci_high")
    )


@pytest.mark.parametrize("stale", [False, True])
def test_landmark_wide_build_checks_grouping_generation(cohort, stale):
    ctx, frame = cohort
    frame[["observed", "event_clock"]] += 96
    install_grouping(ctx, frame, np.arange(len(frame)))
    path = build(cohort, landmark=True, grouped=True, hours=96)
    assert read_population_context(ctx, path) is None
    if stale:
        (ctx.workspace / path).touch()
    result = run_landmark(
        ctx,
        arguments(LANDMARK, path)
        | dict(landmark_hours=96, repeated_stay_policy="patient_cluster"),
    )
    if stale:
        assert result["error_code"] == "method_failed"
        assert result["files"] == [] and read_analysis(ctx)["analyses"] == []
    else:
        assert result["data"]["variance_estimator"] == "cluster_robust"


def test_landmark_receipt_records_default_policy(cohort):
    ctx, _ = cohort
    params = arguments(LANDMARK, build(cohort, landmark=True))
    assert run_landmark(ctx, params)["data"]["repeated_stay_policy"] == "independent"
    (receipt,) = read_analysis(ctx)["analyses"]
    submitted = json.loads(json.dumps(params))
    assert receipt["arguments"]["params"] == submitted
    assert receipt["effective_arguments"]["params"] == submitted | {
        "repeated_stay_policy": "independent"
    }


@pytest.mark.parametrize("grouped", (False, True))
def test_landmark_patient_policy_requires_supported_grouping(cohort, grouped):
    ctx, frame = cohort
    install_grouping(ctx, frame, np.arange(len(frame)) % 12)
    path = build(cohort, landmark=True, grouped=grouped)
    params = arguments(LANDMARK, path) | {"repeated_stay_policy": "patient_cluster"}
    result = run_landmark(ctx, params)
    expected = "method_small_cell" if grouped else "method_failed"
    assert result["error_code"] == expected
    if not grouped:
        assert (
            result["summary"]
            == "Rebuild with verified patient grouping for this policy."
        )
    assert result["files"] == []
    assert read_analysis(ctx)["analyses"] == []


@pytest.mark.parametrize(
    ("update", "code"),
    [
        ({"repeated_stay_policy": None}, "pe_invalid_arguments"),
        ({"repeated_stay_policy": ""}, "pe_invalid_arguments"),
        ({"repeated_stay_policy": True}, "pe_invalid_arguments"),
        ({"primary_level": None}, "pe_invalid_arguments"),
        ({"primary_level": "1"}, "pe_invalid_arguments"),
        ({"primary_level": "3"}, "pe_invalid_arguments"),
        ({"exposure": {"column": "hr", "levels": [0, 1, 2]}}, "pe_invalid_arguments"),
        (
            {"exposure": {"column": "hr", "levels": [0, 1, 1.0], "reference": 0}},
            "pe_invalid_arguments",
        ),
        (
            {"exposure": {"column": "hr", "levels": [0, 1, 2, "2"], "reference": 1}},
            "method_failed",
        ),
        (
            {"exposure": {"column": "hr", "levels": [0, 1, 2], "reference": 3}},
            "pe_invalid_arguments",
        ),
        (
            {"exposure": {"column": "hr", "levels": [0, 1, 2], "reference": 2}},
            "pe_invalid_arguments",
        ),
        ({"exposure_window": [12, 0]}, "pe_invalid_arguments"),
        ({"exposure_window": [0, 8]}, "method_risk_set_mismatch"),
    ],
)
def test_landmark_rejects_mismatched_review(cohort, update, code):
    ctx, _ = cohort
    path = build(cohort, landmark=True)
    result = run_landmark(ctx, arguments(LANDMARK, path) | update)
    assert result["error_code"] == code
    assert result["files"] == []
    assert read_analysis(ctx)["analyses"] == []


def test_landmark_refuses_observed_undeclared_level(cohort):
    ctx, frame = cohort
    frame.loc[frame["hr"].eq(0), "hr"] = 3
    path = build(cohort, landmark=True)
    result = run_landmark(ctx, arguments(LANDMARK, path))
    assert result["error_code"] == "method_failed"
    assert result["files"] == []
    assert read_analysis(ctx)["analyses"] == []


@pytest.mark.parametrize(
    "damage", ("stale", "missing", "truncated", "symlink", "fifo", "hardlink")
)
def test_build_damage_fails_closed(cohort, damage):
    ctx, _ = cohort
    path = ctx.workspace / build(cohort)
    key = "adjusted_association"
    if damage == "truncated":
        (ctx.workspace / "receipts/analysis_calls.json").write_text(
            "{", encoding="utf-8"
        )
    elif damage in {"symlink", "fifo", "hardlink"}:
        original = path.rename(path.with_name("original.parquet"))
        if damage == "symlink":
            path.symlink_to(original)
        elif damage == "hardlink":
            path.hardlink_to(original)
        else:
            import os

            os.mkfifo(path)
    elif damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"synthetic replacement")
    result = run(ctx, key, arguments(key))
    assert result["error_code"] == "method_failed"
    assert result["files"] == []


@pytest.mark.parametrize("corruption", ("empty", "date", "unknown", "invalid_outcome"))
def test_input_failure_does_not_echo_values(cohort, corruption):
    ctx, frame = cohort
    if corruption == "date":
        frame["age"] = pd.Timestamp("2026-01-01")
    elif corruption == "unknown":
        frame["hr"] = "Bearer SYNTHETIC_TOKEN_VALUE"
    elif corruption == "invalid_outcome":
        frame.loc[0, "map"] = 2  # This row has missing exposure.
    else:
        frame["map"] = np.nan
    path = build(cohort)
    key = "adjusted_association"
    actual = run(ctx, key, arguments(key, path))
    expected = "method_small_cell" if corruption == "empty" else "method_failed"
    assert actual["error_code"] == expected
    assert "SYNTHETIC_TOKEN_VALUE" not in json.dumps(actual)
