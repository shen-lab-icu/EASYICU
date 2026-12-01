"""Synthetic legacy parity and guarded dynamic landmark prediction."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext import m_d_dynamic_prediction as dynamic

REFERENCE = Path(__file__).with_name("fixtures") / "x156" / "d_reference.json"
ARGS = {
    "trajectory_path": "tables/trajectory.parquet",
    "followup_path": "tables/followup.parquet",
    "followup_column": "last_assessed_hour",
    "onset": {"concept": "endpoint_marker", "threshold": 1.0},
    "feature_concepts": ["signal", "another_signal"],
    "landmark_hours": [4, 8],
    "horizon_hours": [4, 8],
    "lookback_hours": 4,
    "calibration_bins": 2,
    "evaluation_fraction": 0.4,
    "seed": 71,
}


def synthetic_inputs():
    rng = np.random.default_rng(15604)
    subject_n = 800
    size = 2 * subject_n
    stays = np.arange(size)
    subjects = np.repeat([f"synthetic_{i:04}" for i in range(subject_n)], 2)
    event = rng.choice(
        [np.nan, 3, 4, 6, 8, 10, 12, 14, 16],
        size=size,
        p=[0.25, 0.08, 0.08, 0.08, 0.12, 0.10, 0.10, 0.10, 0.09],
    )
    end = np.where(
        np.isnan(event),
        rng.choice([2, 7, 9, 14, 20], size=size, p=[0.02, 0.03, 0.05, 0.10, 0.80]),
        20,
    )
    followup = pd.DataFrame(
        {
            "stay_id": stays,
            "patient_key": subjects,
            "observed_endpoint_hour": event,
            "last_assessed_hour": end,
        }
    )
    times = np.array([0, 2, 4, 6, 8, 10])

    def long(values, hours, concept):
        return pd.DataFrame(
            dict(
                stay_id=np.repeat(stays, values.shape[1]),
                concept=concept,
                charttime=np.broadcast_to(hours, values.shape).ravel(),
                value_num=values.ravel(),
            )
        )

    synthetic_features = []
    for key in ARGS["feature_concepts"]:
        values = rng.normal(size=(size, len(times)))
        values += (0.18 * (np.isfinite(event) & (event < 12)))[:, None]
        values[rng.uniform(size=values.shape) < 0.04] = np.nan
        synthetic_features.append(long(values, times, key))
    event_hours = np.column_stack([np.zeros(size), np.nan_to_num(event), end])
    marker_values = np.tile([0.0, 1.0, 1.0], (size, 1))
    marker_values[np.isnan(event), 1:] = [np.nan, 0.0]
    onset = long(marker_values, event_hours, "endpoint_marker")
    trajectory = pd.concat([*synthetic_features, onset], ignore_index=True)
    trajectory["value_str"] = None
    return trajectory, followup


@pytest.fixture
def case(tmp_path):
    config = EngineConfig(engine="pi")
    ctx = ToolContext("synthetic", "dynamic", tmp_path, {}, config, tmp_path / "guard")
    (ctx.workspace / "tables").mkdir()
    trajectory, followup = synthetic_inputs()
    _write(ctx, "trajectory", trajectory)
    _write(ctx, "followup", followup)
    return ctx, trajectory, followup


def _write(ctx, name, frame):
    frame.to_parquet(ctx.workspace / f"tables/{name}.parquet", index=False)


def _public(ctx, args=ARGS):
    raw = dynamic.run(ctx, args)
    public, guard = guard_output(raw, ctx)
    assert guard == "passed"
    assert public.get("files") == []
    return public


def _cells(result):
    assert result["status"] == "ok"
    for landmark in result["data"]["landmarks"].values():
        hour = landmark["prediction_time_hours"]
        for key, cell in landmark.items():
            if key.startswith("horizon_"):
                yield (hour, cell["target_horizon_hours"]), cell


def test_legacy_parity(case):
    """Compare deterministic legacy metrics at rel=1e-6 and abs=1e-10."""
    ctx, trajectory, _ = case
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    actual = dict(_cells(_public(ctx)))
    explicit = ARGS | {"onset": None, "event_column": "observed_endpoint_hour"}
    model = dynamic.DynamicPrediction.model_validate(explicit)
    assert dict(_cells(_public(ctx, model))) == actual
    # Common workspace producers may serialize a complete integral identifier as a float.
    trajectory["stay_id"] = trajectory["stay_id"].astype(float)
    _write(ctx, "trajectory", trajectory)
    assert dict(_cells(_public(ctx))) == actual
    assert len(actual) == len(reference["metrics"])
    for expected in reference["metrics"]:
        key = expected["prediction_time_hours"], expected["target_horizon_hours"]
        cell = actual[key]
        assert cell["supported"] is True
        for name in ("n", "events"):
            assert cell[name] == ((expected[name] + 5) // 10) * 10
        for name in expected.keys() - {
            "n",
            "events",
            "prediction_time_hours",
            "target_horizon_hours",
        }:
            assert cell[name] == pytest.approx(expected[name], rel=1e-6, abs=1e-10)
        bins = [
            row
            for row in reference["calibration"]
            if (row["prediction_time_hours"], row["target_horizon_hours"]) == key
        ]
        assert len(cell["calibration"]) == len(bins)
        for idx, row in enumerate(bins, start=1):
            for name in ("observed_event_rate", "mean_predicted_probability"):
                assert cell["calibration"][f"bin_{idx}"][name] == pytest.approx(
                    row[name], rel=1e-6, abs=1e-10
                )


def test_landmark_boundary_changes_only_later_design(case):
    ctx, trajectory, _ = case
    before = dict(_cells(_public(ctx)))
    at_landmark = trajectory["concept"].eq("signal") & trajectory["charttime"].eq(4)
    trajectory.loc[at_landmark, "value_num"] = np.random.default_rng(29).normal(
        90, 9, at_landmark.sum()
    )
    _write(ctx, "trajectory", trajectory)
    after = dict(_cells(_public(ctx)))
    assert all(before[key] == after[key] for key in before if key[0] == 4)
    assert any(
        before[key]["auroc"] != after[key]["auroc"] for key in before if key[0] == 8
    )


def test_outcome_boundaries_are_half_open_and_censoring_is_unknown():
    rows = pd.DataFrame(
        {"event": [3, 4, 8, 9, np.nan, np.nan, 6], "end": [10, 4, 8, 10, 7, 8, 6]}
    )
    outcome = dynamic._outcomes(rows, 4, 4)
    assert outcome.isna().tolist() == [True, False, False, False, True, False, False]
    assert outcome.dropna().tolist() == [1, 0, 0, 0, 1]


def test_split_is_patient_disjoint_and_reused(case, monkeypatch):
    ctx, _, _ = case
    calls = []
    split = dynamic.GroupShuffleSplit.split

    def observe(self, roster, *, groups):
        for train, test in split(self, roster, groups=groups):
            calls.append(groups.nunique())
            assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
            yield train, test

    monkeypatch.setattr(dynamic.GroupShuffleSplit, "split", observe)
    assert all(cell["supported"] for _, cell in _cells(_public(ctx)))
    assert calls == [800]


@pytest.mark.parametrize("size", [0, 18])
def test_sparse_and_empty_cohorts_pass_guard(case, size):
    ctx, trajectory, followup = case
    followup = followup.iloc[:size]
    _write(ctx, "followup", followup)
    retained = trajectory["stay_id"].isin(followup["stay_id"])
    _write(ctx, "trajectory", trajectory.loc[retained])
    cells = list(_cells(_public(ctx)))
    assert len(cells) == 4
    assert all(
        cell == {"supported": False, "target_horizon_hours": key[1]}
        for key, cell in cells
    )


def test_sparse_calibration_partition_is_withheld(case):
    ctx, _, _ = case
    result = _public(ctx, ARGS | {"calibration_bins": 20})
    assert all(
        cell["supported"] and cell["calibration"] == {} for _, cell in _cells(result)
    )


@pytest.mark.parametrize(
    "args",
    [
        None,
        {},
        ARGS | {"onset": None},
        ARGS | {"event_column": "observed_endpoint_hour"},
        ARGS | {"landmark_hours": [8, 4]},
        ARGS | {"horizon_hours": [4, 4]},
        ARGS | {"lookback_hours": True},
        ARGS | {"feature_concepts": [" "]},
        ARGS | {"feature_concepts": ["signal", "signal "]},
        ARGS | {"followup_column": "stay_id"},
        ARGS | {"onset": {"concept": "signal", "op": "unknown"}},
        ARGS | {"trajectory_path": "tables/../other/trajectory.parquet"},
        ARGS | {"trajectory_path": "tables/trajectory.parquet\n"},
    ],
)
def test_invalid_arguments_fail_before_read(case, monkeypatch, args):
    ctx, _, _ = case
    monkeypatch.setattr(
        dynamic,
        "_read",
        lambda *_: pytest.fail("invalid parameters reached a table read"),
    )
    result = _public(ctx, args)
    assert (
        result["status"] == "error" and result["error_code"] == "pe_invalid_arguments"
    )


@pytest.mark.parametrize(
    "case_name",
    [
        "missing_table",
        "truncated_table",
        "missing_column",
        "duplicate_stay",
        "unbound_stay",
        "invalid_event_order",
        "conflicting_tie",
        "datetime",
        "epoch",
        "boolean",
        "fractional_unit",
        "blank_patient",
    ],
)
def test_invalid_table_is_masked(case, case_name):
    ctx, trajectory, followup = case
    if case_name == "missing_table":
        (ctx.workspace / ARGS["followup_path"]).unlink()
    elif case_name == "truncated_table":
        (ctx.workspace / ARGS["followup_path"]).write_bytes(b"PAR1")
    elif case_name == "missing_column":
        _write(ctx, "followup", followup.drop(columns="patient_key"))
    elif case_name == "duplicate_stay":
        _write(ctx, "followup", pd.concat([followup, followup.iloc[:1]]))
    elif case_name == "unbound_stay":
        _write(ctx, "followup", followup.iloc[1:])
    elif case_name == "invalid_event_order":
        _write(ctx, "followup", followup.assign(last_assessed_hour=0))
    elif case_name == "conflicting_tie":
        row = trajectory.iloc[:1].assign(value_num=123)
        _write(ctx, "trajectory", pd.concat([trajectory, row]))
    elif case_name == "datetime":
        trajectory["charttime"] = pd.Timestamp("2024-01-01")
        _write(ctx, "trajectory", trajectory)
    elif case_name == "boolean":
        _write(ctx, "followup", followup.assign(last_assessed_hour=True))
    elif case_name == "epoch":
        _write(ctx, "followup", followup.assign(last_assessed_hour=1712345678))
    elif case_name == "fractional_unit":
        trajectory["stay_id"] = trajectory["stay_id"] + 0.5
        _write(ctx, "trajectory", trajectory)
    elif case_name == "blank_patient":
        _write(ctx, "followup", followup.assign(patient_key=" "))
    result = _public(ctx)
    assert result["status"] == "error" and result["error_code"] == "pe_dynamic_inputs"
    assert set(result["data"]) == {"error_class"}


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_workspace_file_boundary(case, kind):
    ctx, _, _ = case
    allowed = ctx.workspace / ARGS["trajectory_path"]
    alias = allowed.with_name("alias.parquet")
    if kind == "symlink":
        alias.symlink_to(allowed)
    elif kind == "hardlink":
        os.link(allowed, alias)
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO requires POSIX")
        os.mkfifo(alias)
    result = _public(ctx, ARGS | {"trajectory_path": "tables/alias.parquet"})
    assert result["status"] == "error" and result["error_code"] == "pe_dynamic_inputs"


@pytest.mark.parametrize("value", ["2024-01-01", 1712345678, "Bearer AbcD1234_example"])
def test_guard_refuses_row_like_coordinates(case, value):
    ctx, _, _ = case
    raw = dynamic.run(ctx, ARGS)
    raw["data"]["landmarks"]["landmark_1"]["prediction_time_hours"] = value
    assert guard_output(raw, ctx)[1] == "blocked"
