"""Synthetic legacy parity and disclosure checks for split conformal sets."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext.m_i_conformal import METHODS

(METHOD,) = METHODS
PARAMS = {
    "table_path": "tables/scored.parquet",
    "probability_column": "risk-score",
    "outcome_column": "binary flag",
    "subject_id_column": "subject_key",
    "split_column": "split",
    "calibration_split": "calibrate",
    "evaluation_split": "evaluate",
    "alpha": 0.2,
}
REFERENCE = Path(__file__).parent / "fixtures/x156/i_reference.json"


def synthetic_scores():
    cells = [
        ("calibrate", 0, [(0.10, 70), (0.30, 15), (0.55, 12)]),
        ("calibrate", 1, [(0.70, 12), (0.40, 8), (0.20, 4)]),
        ("evaluate", 0, [(0.30, 32), (0.35, 17), (0.50, 14), (0.80, 25)]),
        ("evaluate", 1, [(0.30, 13), (0.35, 18), (0.50, 27), (0.80, 35)]),
        ("train", 0, [(None, 12)]),
    ]
    frame = pd.DataFrame(
        [
            (split, y, p)
            for split, y, cells in cells
            for p, n in cells
            for _ in range(n)
        ],
        columns=["split", "binary flag", "risk-score"],
    )
    return frame.assign(subject_key=range(len(frame)))


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / PARAMS["table_path"]
    path.parent.mkdir()
    config = EngineConfig(engine="pi")
    ctx = ToolContext("fixture", "run", tmp_path, {}, config, tmp_path / "guard.jsonl")
    return ctx, path


def evaluate(workspace, frame, **options):
    ctx, path = workspace
    frame.to_parquet(path, index=False)
    return invoke(ctx, PARAMS | options)


def invoke(ctx, args):
    raw = METHOD["run"](ctx, args)
    guarded, decision = guard_output(raw, ctx)
    assert decision == "passed"
    assert guarded == raw
    assert guarded["files"] == []
    return guarded


@pytest.mark.parametrize(
    ("mode", "mondrian", "alpha"),
    [
        ("marginal", False, 0.2),
        ("mondrian", True, 0.2),
        ("upper_bound", True, 0.005),
    ],
)
def test_legacy_parity(workspace, mode, mondrian, alpha):
    reference = json.loads(REFERENCE.read_text())[mode]
    frame = synthetic_scores().sample(frac=1, random_state=21)
    frame["split"] = " " + frame["split"] + " "
    frame["binary flag"] = frame["binary flag"].astype(bool if mondrian else float)
    result = evaluate(workspace, frame, mondrian=mondrian, alpha=alpha)
    assert result["status"] == "ok"
    data = result["data"]
    assert (data["calibration_n"], data["evaluation_n"]) == (120, 180)
    assert (data["alpha"], data["mondrian"]) == (alpha, mondrian)
    # The legacy uses four decimal places. Compare at relative tolerance 1e-6.
    assert data.pop("per_class_coverage") == pytest.approx(
        reference.pop("per_class_coverage"), rel=1e-6
    )
    assert {k: data[k] for k in reference} == pytest.approx(reference, rel=1e-6)
    assert len(data) == len(reference) + 4


@pytest.mark.parametrize(
    "args",
    [
        None,
        {},
        PARAMS | {"calibration_split": "  "},
        PARAMS | {"evaluation_split": " calibrate "},
        PARAMS | {"split_column": " binary flag "},
        PARAMS | {"mondrian": None},
        PARAMS | {"alpha": True},
        PARAMS | {"alpha": 1},
        PARAMS | {"table_path": "tables/../scored.parquet"},
    ],
)
def test_bad_params(workspace, args):
    output = invoke(workspace[0], args)
    assert output["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize("target", ["calibrate", "evaluate", "train"])
def test_overlapping_subjects(workspace, target):
    frame = synthetic_scores()
    index = frame.index[frame["split"].eq(target)][-1]
    frame.loc[index, "subject_key"] = frame.loc[0, "subject_key"]
    result = evaluate(workspace, frame)
    assert result["error_code"] == "method_failed"
    assert set(result["data"]) == {"error_class"}


def test_bad_rows(workspace):
    f = synthetic_scores()
    for frame in (
        f.iloc[:0],
        f.drop(columns="binary flag"),
        f.assign(split=" "),
        f.assign(split=f["split"].replace("evaluate", "unused")),
        f.assign(**{"binary flag": 2}),
        f.assign(**{"risk-score": False}),
        f.assign(**{"risk-score": pd.Timestamp("2000-01-01")}),
        f.assign(**{"risk-score": 2}),
        f.assign(**{"risk-score": float("nan")}),
    ):
        assert evaluate(workspace, frame)["error_code"] == "method_failed"


@pytest.mark.parametrize(
    "kind", ["missing", "truncated", "symlink", "hardlink", "fifo"]
)
def test_bad_file(workspace, kind):
    ctx, path = workspace
    target = ctx.workspace / "outside.parquet"
    if kind == "truncated":
        path.write_bytes(b"PAR1")
    elif kind in ("symlink", "hardlink"):
        synthetic_scores().to_parquet(target, index=False)
        path.symlink_to(target) if kind == "symlink" else os.link(target, path)
    elif kind == "fifo":
        os.mkfifo(path)
    assert invoke(ctx, PARAMS)["error_code"] == "method_failed"


def test_small_cohort_and_complementary_suppression(workspace):
    frame = synthetic_scores()
    is_test = frame["split"].eq("evaluate")
    small = pd.concat([frame[~is_test], frame[is_test].iloc[:9]])
    result = evaluate(workspace, small)
    assert result["error_code"] == "method_small_cell" and result["data"] == {}

    overlap = frame.index[is_test & frame["risk-score"].eq(0.50)]
    frame.loc[overlap[1:], "risk-score"] = 0.80
    result = evaluate(workspace, frame, mondrian=False)
    assert result["status"] == "ok"
    data = result["data"]
    assert (data["calibration_n"], data["evaluation_n"]) == (120, 180)
    assert all(
        data[key] is None
        for key in ("coverage", "mean_set_size", "empty_fraction", "uncertain_fraction")
    )
    assert data["per_class_coverage"] == {"class_zero": None, "class_one": None}
