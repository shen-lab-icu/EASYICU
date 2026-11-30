"""Synthetic legacy parity and guarded dynamic landmark prediction."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score

from easyicu.pi_engine.builder_context import builder_context_fields
from easyicu.pi_engine.builder_definitions import definition_record
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext import m_d_dynamic_prediction as dynamic
from easyicu.pi_engine.receipts import (
    _ANALYSIS_FILE,
    dispatch_recorded,
    read_analysis,
    record_analysis,
)
from easyicu.pi_engine.tools_data import BuildTableParams, _stage_table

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
EXPLICIT = ARGS | {"onset": None, "event_column": "observed_endpoint_hour"}
WITHHELD_CELLS = {(4, 8), (8, 4)}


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


def _write(ctx, name, frame, *, tags=None, grouped=True):
    # Stage the synthetic input with the builder's writer and record its guarded result.
    path = f"tables/{name}.parquet"
    args = dict(
        name=name,
        concepts=[{"key": "age"}],
        include_patient_key=name == "followup" and grouped,
    )
    params = BuildTableParams.model_validate(args)
    rules = {"index_stay": "all", "chronic_dialysis": {"status": "disabled"}}
    n = "<10" if len(frame) < 10 else ((len(frame) + 5) // 10) * 10
    data = dict(
        path=path,
        definitions=[definition_record("population", rules)],
        columns={},
        cohort_flow={},
        n_rows=n,
        patient_identity_available=grouped,
    )
    with _stage_table(frame, ctx.workspace / path, absence_semantics=tags) as info:
        stamp = f"{ctx.config.min_cell}/{info.st_ino:x}-{info.st_mtime_ns:x}"
        data.update(builder_context_fields("miiv", params, data, stamp, None))
    output, guard = guard_output(dict(status="ok", data=data, files=[path]), ctx)
    assert guard == "passed"
    record_analysis(ctx, "pe_data_build_table", args, output | {"guard": guard})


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


def test_legacy_parity(case, monkeypatch):
    """Compare deterministic legacy metrics at rel=1e-6 and abs=1e-10."""
    ctx, trajectory, _ = case
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    fitted = []
    calibrate = dynamic._calibration

    def observe(ctx, labels, probabilities, patients, bins, minimum, reference):
        edges = np.quantile(probabilities, np.linspace(0, 1, bins + 1))
        membership = np.searchsorted(edges[1:-1], probabilities)
        calibration = []
        for cell in np.unique(membership):
            selected = membership == cell
            n, events = selected.sum(), int(labels[selected].sum())
            calibration.append(
                dict(
                    mean_predicted_probability=probabilities[selected].mean(),
                    observed_event_rate=((events + 5) // 10) / ((n + 5) // 10),
                )
            )
        fitted.append(
            dict(
                auroc=roc_auc_score(labels, probabilities),
                brier_score=brier_score_loss(labels, probabilities),
                mean_predicted_probability=probabilities.mean(),
                calibration=calibration,
            )
        )
        return calibrate(ctx, labels, probabilities, patients, bins, minimum, reference)

    monkeypatch.setattr(dynamic, "_calibration", observe)
    actual = dict(_cells(_public(ctx)))
    legacy = dict(zip((key for key in actual if actual[key]["supported"]), fitted))
    model = dynamic.DynamicPrediction.model_validate(EXPLICIT)
    assert dict(_cells(_public(ctx, model))) == actual
    # Common workspace producers may serialize a complete integral identifier as a float.
    trajectory["stay_id"] = trajectory["stay_id"].astype(float)
    _write(ctx, "trajectory", trajectory)
    assert dict(_cells(_public(ctx))) == actual
    assert len(actual) == len(reference["metrics"])
    for key in WITHHELD_CELLS:
        assert actual[key] == dict(supported=False, target_horizon_hours=key[1])
    for expected in reference["metrics"]:
        key = expected["prediction_time_hours"], expected["target_horizon_hours"]
        cell = actual[key]
        if key in WITHHELD_CELLS or cell["calibration_status"] != "ok":
            isolated = ARGS | {"landmark_hours": [key[0]], "horizon_hours": [key[1]]}
            cell = dict(_cells(_public(ctx, isolated)))[key]
            legacy[key] = fitted[-1]
        assert cell["supported"] is True
        for name in ("n", "events"):
            assert cell[name] == ((expected[name] + 5) // 10) * 10
        for name in expected.keys() - {
            "n",
            "events",
            "observed_event_rate",
            "auroc",
            "prediction_time_hours",
            "target_horizon_hours",
        }:
            expected_metric = pytest.approx(expected[name], rel=1e-6, abs=1e-10)
            assert legacy[key][name] == expected_metric
        assert cell["observed_event_rate"] == cell["events"] / cell["n"]
        assert round(legacy[key]["auroc"], 3) == pytest.approx(
            round(expected["auroc"], 3), rel=1e-6, abs=1e-10
        )
        assert cell["auroc_status"] == "ok"
        bins = [
            row
            for row in reference["calibration"]
            if (row["prediction_time_hours"], row["target_horizon_hours"]) == key
        ]
        assert len(cell["calibration"]) == len(bins)
        for idx, row in enumerate(bins, start=1):
            actual_bin = legacy[key]["calibration"][idx - 1]
            assert actual_bin["mean_predicted_probability"] == pytest.approx(
                row["mean_predicted_probability"], rel=1e-6, abs=1e-10
            )
            # The fixture's quantile bins have equal size up to one stay.
            n = (expected["n"] + len(bins) - idx) // len(bins)
            events = round(row["observed_event_rate"] * n)
            assert actual_bin["observed_event_rate"] == ((events + 5) // 10) / (
                (n + 5) // 10
            )


def test_landmark_boundary_changes_only_later_design(case):
    ctx, trajectory, roster = case
    before = dict(_cells(_public(ctx)))
    at_landmark = trajectory["concept"].eq("signal") & trajectory["charttime"].eq(4)
    event = roster[EXPLICIT["event_column"]].between(8, 16, inclusive="left")
    trajectory.loc[at_landmark, "value_num"] += trajectory.loc[
        at_landmark, "stay_id"
    ].map(event)
    _write(ctx, "trajectory", trajectory)
    after = dict(_cells(_public(ctx)))
    assert all(before[key] == after[key] for key in before if key[0] == 4)
    assert after[8, 8]["auroc_status"] == "ok"
    assert before[8, 8]["auroc"] != after[8, 8]["auroc"]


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
    withheld = {key for key, cell in _cells(_public(ctx)) if not cell["supported"]}
    assert withheld == WITHHELD_CELLS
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
        cell["supported"]
        and cell["calibration"] == {}
        and cell["calibration_status"] == "withheld_small_cells"
        and all(
            cell[key] is None
            for key in ("mean_predicted_probability", "brier_score", "auroc")
        )
        for key, cell in _cells(result)
        if key not in WITHHELD_CELLS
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


def _probe_inputs(case):
    ctx, trajectory, roster = case
    groups = roster["patient_key"]
    split = dynamic.GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=71)
    train, test = next(split.split(roster, groups=groups))
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    roster[event], roster[end] = np.nan, 20
    roster.loc[train[:180], event] = 6
    roster.loc[test, end] = 4
    return ctx, trajectory, roster, train, test


def test_guarded_rates_hide_exact_counts_and_single_horizon_increment(case):
    ctx, _, roster, _, test = _probe_inputs(case)
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    roster.loc[test[:585], end] = 20
    roster.loc[test[:103], event] = 6
    roster.loc[test[103], event] = 8
    _write(ctx, "followup", roster)
    first, later = dict(
        _cells(
            _public(ctx, EXPLICIT | {"landmark_hours": [4], "horizon_hours": [4, 5]})
        )
    ).values()
    assert (first["n"], first["events"]) == (590, 100)
    assert first["observed_event_rate"] == 100 / 590
    assert first["observed_event_rate"] != 103 / 585
    assert later == {"target_horizon_hours": 5, "supported": False}


def _probe_cells(ctx, hours=(4,)):
    args = EXPLICIT | {"landmark_hours": list(hours), "horizon_hours": [4]}
    return dict(_cells(_public(ctx, args)))


def test_joint_metric_vector_uses_rounded_supports(case):
    ctx, trajectory, roster, train, held_out = _probe_inputs(case)
    held_out = held_out.reshape(-1, 2).T.ravel()
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    high = np.r_[train[:150], train[180:300], held_out[:61], held_out[103:334]]
    trajectory["value_num"] = trajectory["stay_id"].isin(high).astype(float)
    _write(ctx, "trajectory", trajectory)
    roster.loc[held_out[:585], end] = 20
    roster.loc[held_out[:103], event] = 6
    _write(ctx, "followup", roster)
    first = _probe_cells(ctx)[4, 4]

    # Two exact supports in the same rounding buckets must yield one joint release.
    roster.loc[held_out[585], [end, event]] = [20, 6]
    _write(ctx, "followup", roster)
    assert _probe_cells(ctx)[4, 4] == first
    assert (first["n"], first["events"], first["auroc_status"]) == (590, 100, "ok")
    low, high = first["calibration"].values()
    p, q = low["mean_predicted_probability"], high["mean_predicted_probability"]
    assert p < q and first["mean_predicted_probability"] == pytest.approx((p + q) / 2)
    brier = (40 * (1 - p) ** 2 + 250 * p**2 + 60 * (1 - q) ** 2 + 230 * q**2) / 580
    assert first["brier_score"] == pytest.approx(brier)
    assert first["auroc"] == round((1 + 60 / 100 - 230 / 480) / 2, 3)


def test_mixed_score_bin_preserves_the_joint_release(case):
    ctx, trajectory, roster, train, held_out = _probe_inputs(case)
    held_out = held_out.reshape(-1, 2).T.ravel()
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    scores = np.zeros(len(roster))
    scores[np.r_[train[:150], train[180:300], held_out[:61], held_out[103:282]]] = 2
    scores[np.r_[train[300:360], held_out[:31], held_out[103:192], held_out[585]]] = 1
    trajectory["value_num"] = scores[trajectory["stay_id"]]
    _write(ctx, "trajectory", trajectory)
    roster.loc[held_out[:585], end] = 20
    roster.loc[held_out[:103], event] = 6
    _write(ctx, "followup", roster)
    before = _probe_cells(ctx)[4, 4]
    assert before["supported"] and before["auroc_status"] == "ok"
    assert len(before["calibration"]) == 2

    # The mixed-score bin goes from 120 to 121 middle scores in the same bucket.
    roster.loc[held_out[585], [end, event]] = [20, 6]
    _write(ctx, "followup", roster)
    assert _probe_cells(ctx)[4, 4] == before


@pytest.mark.parametrize("per_class", [10, 49, 50, 55])
def test_small_auroc_rank_lattice_is_withheld(case, per_class):
    ctx, trajectory, roster, train, held_out = _probe_inputs(case)
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    unique = ~roster.iloc[held_out]["patient_key"].duplicated().to_numpy()
    rank_probe = per_class == 10
    evaluation = held_out[unique][: 2 * per_class + rank_probe]
    roster.loc[evaluation, end] = 20
    roster.loc[evaluation[: per_class + rank_probe], event] = 6
    scores = np.zeros(len(roster))
    scores[train[:180]] = 1
    scores[evaluation] = np.arange(len(evaluation)) % 2
    if rank_probe:
        scores[evaluation] = np.r_[9, np.arange(11, 21), np.arange(9), 10] / 20
        # One misordered pair produces 0.991, attainable only at n=21 in this bucket.
        assert round(roc_auc_score(np.arange(21) < 11, scores[evaluation]), 3) == 0.991
    trajectory["value_num"] = scores[trajectory["stay_id"]]
    _write(ctx, "trajectory", trajectory)
    _write(ctx, "followup", roster)
    cell = _probe_cells(ctx)[4, 4]
    expected_n = 20 if rank_probe else ((2 * per_class + 5) // 10) * 10
    assert cell["supported"] and cell["n"] == expected_n
    expected = (None, "withheld_small_support") if per_class < 55 else (0.5, "ok")
    assert (cell["auroc"], cell["auroc_status"]) == expected
    if per_class in (49, 50):
        assert (cell["events"], cell["calibration_status"]) == (50, "ok")


def test_rank_eligibility_matches_at_equal_rounded_support(case):
    ctx, trajectory, roster, train, held_out = _probe_inputs(case)
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    evaluation = held_out.reshape(-1, 2).T.ravel()[:120]
    high = np.r_[train[:180], evaluation[29:49], evaluation[80:]]
    trajectory["value_num"] = trajectory["stay_id"].isin(high).astype(float)
    _write(ctx, "trajectory", trajectory)
    roster.loc[evaluation, end] = 20
    roster.loc[evaluation[:49], event] = 6
    _write(ctx, "followup", roster)
    before = _probe_cells(ctx)[4, 4]
    assert before["supported"] and len(before["calibration"]) == 2
    assert (before["auroc"], before["auroc_status"]) == (None, "withheld_small_support")

    roster.loc[evaluation[49], event] = 6
    _write(ctx, "followup", roster)
    assert _probe_cells(ctx)[4, 4] == before


def test_overlapping_landmarks_withhold_small_transition(case):
    ctx, _, roster, _, held_out = _probe_inputs(case)
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    roster.loc[held_out[:585], end] = 20
    roster.loc[held_out[:104], event] = 6
    roster.loc[held_out[104], event] = 8
    _write(ctx, "followup", roster)
    assert _probe_cells(ctx, (5,))[5, 4]["supported"]
    grid = _probe_cells(ctx, (4, 5))
    assert grid[4, 4] == _probe_cells(ctx)[4, 4] and grid[4, 4]["supported"]
    assert grid[5, 4] == {"target_horizon_hours": 4, "supported": False}


def test_landmark_horizon_grid_withholds_only_the_fine_transition(case):
    ctx, trajectory, roster, train, held_out = _probe_inputs(case)
    held_out = held_out.reshape(-1, 2).T.ravel()
    event, end = EXPLICIT["event_column"], EXPLICIT["followup_column"]
    high = np.r_[train[:150], train[180:300], held_out[21:290]]
    trajectory["value_num"] = trajectory["stay_id"].isin(high).astype(float)
    _write(ctx, "trajectory", trajectory)
    roster.loc[held_out[:585], end] = 20
    roster.loc[held_out[:105], event] = 6
    # One low-score and nine high-score events leave at the final landmark.
    roster.loc[held_out[20:30], event] = 5
    _write(ctx, "followup", roster)
    args = EXPLICIT | {"landmark_hours": [4, 5, 6], "horizon_hours": [4, 5]}
    grid = dict(_cells(_public(ctx, args)))
    assert grid[6, 4]["calibration"] == grid[6, 5]["calibration"] == {}

    for (landmark, horizon), cell in grid.items():
        assert cell["supported"]
        if landmark < 6:
            assert cell["calibration_status"] == "ok" and len(cell["calibration"]) == 2
            continue
        isolated = args | {"landmark_hours": [landmark], "horizon_hours": [horizon]}
        alone = dict(_cells(_public(ctx, isolated)))[landmark, horizon]
        assert alone["calibration_status"] == "ok"
        assert cell == {
            "supported": True,
            "target_horizon_hours": horizon,
            "n": alone["n"],
            "events": alone["events"],
            "observed_event_rate": alone["observed_event_rate"],
            "calibration_status": "withheld_small_cells",
            "calibration": {},
            "mean_predicted_probability": None,
            "brier_score": None,
            "auroc": None,
            "auroc_status": "withheld_small_support",
        }


@pytest.mark.parametrize(
    "problem", ["unreceipted", "role", "projection", "replacement", "corrupt"]
)
def test_table_generations_and_patient_projection_are_required(case, problem):
    ctx, trajectory, roster = case
    args = ARGS
    journal = ctx.workspace / _ANALYSIS_FILE
    if problem in {"unreceipted", "role"}:
        roster["person_group"] = roster["stay_id"]
        _write(ctx, "followup", roster)
        args = ARGS | {"patient_column": "person_group"}
        if problem == "unreceipted":
            journal.unlink()
            args = ARGS
    elif problem == "projection":
        _write(ctx, "followup", roster, grouped=False)
    elif problem == "replacement":
        trajectory.to_parquet(ctx.workspace / ARGS["trajectory_path"], index=False)
    else:
        journal.write_text('{"tables":', encoding="utf-8")
    assert _public(ctx, args)["error_code"] == "pe_dynamic_inputs"


def test_fractional_landmark_excludes_partly_future_bucket(case):
    ctx, trajectory, _ = case
    args = EXPLICIT | {"landmark_hours": [4.5], "horizon_hours": [4]}
    before = dict(_cells(_public(ctx, args)))
    assert before[(4.5, 4)]["supported"]
    bucket = (trajectory["concept"] == "signal") & (trajectory["charttime"] == 4)
    # A measurement charted at 4.75 is stored in bucket 4.
    trajectory.loc[bucket, "value_num"] = np.random.default_rng(29).normal(
        90, 9, bucket.sum()
    )
    _write(ctx, "trajectory", trajectory)
    assert dict(_cells(_public(ctx, args))) == before


def test_positive_only_and_unobserved_endpoints_stay_unknown(case):
    ctx, trajectory, roster = case
    assessed = dict(_cells(_public(ctx, EXPLICIT)))
    event = EXPLICIT["event_column"]
    _write(
        ctx,
        "followup",
        roster,
        tags={event: "positive_only_event", f"{event}\0": "as_recorded"},
    )
    without_negatives = dict(_cells(_public(ctx, EXPLICIT)))
    assert without_negatives[(4, 4)]["n"] < assessed[(4, 4)]["n"]
    late_negative = (
        (trajectory["concept"] == "endpoint_marker")
        & (trajectory["value_num"] == 0)
        & (trajectory["charttime"] > 0)
    )
    _write(ctx, "trajectory", trajectory.loc[~late_negative])
    assert dict(_cells(_public(ctx))) == without_negatives


@pytest.mark.parametrize("mode", [{"op": "present"}, {"positive_values": ["Detected"]}])
def test_categorical_onset_matches_numeric_reference(case, mode):
    ctx, trajectory, _ = case
    expected = dict(_cells(_public(ctx)))
    endpoint = trajectory["concept"].eq("endpoint_marker")
    trajectory.loc[endpoint, "value_str"] = trajectory.loc[endpoint, "value_num"].map(
        {0: "no", 1: "detected"}
    )
    trajectory.loc[endpoint, "value_num"] = np.nan
    _write(ctx, "trajectory", trajectory)
    args = ARGS | {"onset": {"concept": "endpoint_marker", **mode}}
    assert dict(_cells(_public(ctx, args))) == expected


def test_unknown_feature_fails_closed(case):
    ctx, _, _ = case
    assert (
        _public(ctx, ARGS | {"feature_concepts": ["misspelled_signal"]})["error_code"]
        == "pe_dynamic_inputs"
    )


@pytest.mark.parametrize("term", ["patient_id", "2024-01-01", "Clinical signal-rate"])
def test_declared_feature_names_pass_guard_before_receipt(case, term):
    ctx, trajectory, _ = case
    trajectory["concept"] = trajectory["concept"].replace("signal", term)
    _write(ctx, "trajectory", trajectory)
    args = ARGS | {"feature_concepts": [term]}
    result = dispatch_recorded(
        "pe_methods_ext", {"method": "dynamic_prediction", "params": args}, ctx
    )
    analyses = read_analysis(ctx)["analyses"]
    if term != "Clinical signal-rate":
        assert result["error_code"] == "pe_dynamic_inputs" and not analyses
    else:
        assert result["status"] == "ok" and result["guard"] == "passed" and analyses


def test_single_patient_feature_is_withheld(case):
    ctx, trajectory, _ = case
    selected = trajectory["concept"].eq("signal") & trajectory["stay_id"].ne(0)
    trajectory.loc[selected, "value_num"] = np.nan
    _write(ctx, "trajectory", trajectory)
    cells = list(_cells(_public(ctx)))
    assert all(
        cell == {"supported": False, "target_horizon_hours": key[1]}
        for key, cell in cells
    )
