"""Synthetic legacy parity and disclosure boundaries for the X156-W ports."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.methods_ext import (
    m_w_calibration_metrics as calibration,
    m_w_km_logrank as km,
    m_w_time_varying_cox as cox,
)
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis

TABLE = "tables/synthetic.parquet"
REF = Path(__file__).parent / "fixtures" / "x156" / "w_reference.json"
COX = dict(
    stay="stay_id",
    cluster="subject_id",
    start="window start",
    stop="window stop",
    event="event",
    covariates=["study arm", "baseline-score"],
)
KM = dict(
    duration="elapsed",
    event="event",
    group_by="study arm",
    group_levels=["usual care", "active-arm"],
    evaluation_times=[6],
)
CAL = dict(outcome="event", probability="predicted-risk")


def panel():
    rng = np.random.default_rng(9145)
    output = []
    for i in range(264):
        end = float(rng.integers(3, 29))
        event, arm, next_arm = rng.integers(0, 2, size=3)
        score = rng.normal()
        if end > 5:
            output.append((i, i // 2, 0, 5, 0, arm, score))
            output.append((i, i // 2, 5, end, event, next_arm, score))
        else:
            output.append((i, i // 2, 0, end, event, arm, score))
    return pd.DataFrame(
        output,
        columns=[
            "stay_id",
            "subject_id",
            "window start",
            "window stop",
            "event",
            "study arm",
            "baseline-score",
        ],
    ).sample(frac=1, random_state=44)


def survival(k=2):
    rng = np.random.default_rng(446)
    return pd.DataFrame(
        (
            (float(rng.integers(1 + i, 11 + 2 * i)), bool(j % 2), name)
            for i, name in enumerate(["usual care", "active-arm", "other care"][:k])
            for j in range(76)
        ),
        columns=["elapsed", "event", "study arm"],
    )


def scores():
    rng = np.random.default_rng(902)
    p = rng.uniform(0.1, 0.9, 114)
    p[:4] = [0, 1, 1, 0]
    return pd.DataFrame(
        {"event": rng.random(len(p)) < (0.16 + 0.5 * p), "predicted-risk": p}
    )


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "tables").mkdir()
    (tmp_path / "receipts").mkdir()
    return ToolContext(
        "synthetic",
        "w",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


def params(ctx, frame, model):
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    return dict(table_path=TABLE, model=model)


def direct(ctx, module, arguments):
    raw = module.METHODS[0]["run"](ctx, arguments)
    guarded, decision = guard_output(raw, ctx)
    assert decision == "passed"
    return guarded


def dispatch(ctx, module, arguments):
    return dispatch_recorded(
        "pe_methods_ext", dict(method=module.METHODS[0]["key"], params=arguments), ctx
    )


# Deterministic legacy oracle, including native survival score tests on its Cox design.
def parity(actual, expected):
    for key, value in expected.items():
        if isinstance(value, dict):
            parity(actual[key], value)
        elif isinstance(value, float):
            assert actual[key] == pytest.approx(value, rel=1e-6, abs=1e-8)
        else:
            assert actual[key] == value


@pytest.mark.parametrize("cut", [None, 12], ids=["updated", "step-interactions"])
def test_cox_legacy_parity(ctx, cut):
    args = params(ctx, panel(), COX | dict(time_cut=cut))
    result = direct(ctx, cox, args)
    assert result["status"] == "ok"
    parity(result["data"], json.loads(REF.read_text())[f"cox_{cut}"])
    assert result["data"]["n"] == 260


@pytest.mark.parametrize("k", [2, 3])
def test_km_legacy_parity(ctx, k):
    levels = KM["group_levels"] + (["other care"] if k == 3 else [])
    args = params(ctx, survival(k), KM | dict(group_levels=levels))
    result = direct(ctx, km, args)
    assert result["status"] == "ok"
    ref = json.loads(REF.read_text())[f"km_{k}"]
    parity(result["data"]["logrank"], ref["logrank"])
    assert result["data"]["tables"][0]["rows"][0] == ["group_1", 80, 40]
    assert [row["estimate"] for row in result["data"]["estimates"]] == pytest.approx(
        ref["estimates"], rel=1e-6, abs=1e-8
    )


def test_logrank_independent_of_curve_horizon(ctx):
    args = params(ctx, survival(), KM | dict(evaluation_times=[90]))
    result = dispatch(ctx, km, args)
    assert result["guard"] == "passed" and result["status"] == "ok"
    assert all(not row["supported"] for row in result["data"]["estimates"])
    assert result["data"]["logrank"]["supported"]


def test_calibration_legacy_parity(ctx):
    result = direct(ctx, calibration, params(ctx, scores(), CAL))
    assert result["status"] == "ok"
    parity(result["data"], json.loads(REF.read_text())["calibration"])
    assert result["data"]["n"] == 110


# A constant probability makes the exact Brier score reveal exact prevalence.
@pytest.mark.parametrize("mode", ["constant", "separated"])
def test_calibration_nonestimable_brier(ctx, mode):
    frame = scores()
    frame[CAL["probability"]] = 0.4 if mode == "constant" else frame.event.astype(float)
    result = direct(ctx, calibration, params(ctx, frame, CAL))
    data = result["data"]
    assert result["status"] == "ok"
    assert data["calibration_intercept"] is data["calibration_slope"] is None
    expected = json.loads(REF.read_text())[mode]
    parity(data, expected | ({"brier_score": None} if mode == "constant" else {}))


def test_km_small_complement(ctx):
    frame = survival()
    frame.loc[frame["study arm"].eq("active-arm"), "event"] = True
    frame.loc[frame.index[-3:], "event"] = False
    result = direct(ctx, km, params(ctx, frame, KM))
    data = result["data"]
    assert result["status"] == "ok"
    assert data["logrank"] == {"supported": False, "unsupported_reason": "small_cell"}
    assert data["tables"][0]["rows"][-1][2] is None
    assert not data["estimates"][-1]["supported"]


def test_calibration_small_complement(ctx):
    frame = scores()
    frame["event"] = True
    frame.loc[:2, "event"] = False
    result = direct(ctx, calibration, params(ctx, frame, CAL))
    assert result["error_code"] == "method_small_cell" and not result["data"]


def test_cox_small_and_early_event(ctx):
    frame = panel()
    small = frame["stay_id"] < 5
    result = direct(ctx, cox, params(ctx, frame[small], COX))
    assert result["error_code"] == "method_small_cell" and not result["data"]
    early = frame["window stop"].eq(5) & frame["window start"].eq(0)
    frame.loc[frame.index[early][0], "event"] = 1
    result = direct(ctx, cox, params(ctx, frame, COX))
    assert result["error_code"] == "method_failed" and not result["data"]


def late_panel(late_events, late=3):
    """Reviewer probe: arm 1 has 25 clusters but only `late` at risk after t=10."""
    rng, rows = np.random.default_rng(3), []
    for arm, n, low, high in (
        (0, 120, 2, 30),
        (1, 25 - late, 2, 10),
        (1, late, 12, 30),
    ):
        for i in range(n):
            event = i < late_events if low == 12 else arm or i % 2
            stop = float(rng.integers(low, high))
            rows.append(
                (len(rows), len(rows), 0.0, stop, int(event), arm, rng.normal())
            )
    roles = [COX[key] for key in ("stay", "cluster", "start", "stop", "event")]
    return pd.DataFrame(rows, columns=roles + COX["covariates"])


@pytest.mark.parametrize("k", [0, 1, 2])
def test_cox_time_cut_withholds_small_late_cell(ctx, k):
    result = direct(ctx, cox, params(ctx, late_panel(k), COX | dict(time_cut=10.0)))
    assert result["error_code"] == "withheld_small_cells" and not result["data"]
    args = params(ctx, late_panel(12, late=14), COX | dict(time_cut=10.0))
    result = direct(ctx, cox, args)
    assert result["status"] == "ok"


@pytest.mark.parametrize("k", [0, 1, 12])
def test_cox_binary_level_event_floor(ctx, k):
    frame = late_panel(0, late=0)
    arm = frame[COX["covariates"][0]].eq(1)
    frame.loc[arm, "event"] = (np.arange(arm.sum()) < k).astype(int)
    args = params(ctx, frame, COX)
    port = direct(ctx, cox, args)
    legacy = dispatch_recorded("pe_methods_time_varying_cox", args, ctx)
    assert legacy["guard"] == "passed"
    assert [port["status"], legacy["status"]] == ["ok" if k > 9 else "error"] * 2
    assert k > 9 or port["error_code"] == "method_small_cell"


CASES = [(cox, panel, COX), (km, survival, KM), (calibration, scores, CAL)]


@pytest.mark.parametrize("mod,factory,model", CASES)
def test_typed_inputs_and_no_receipt(ctx, mod, factory, model):
    assert direct(ctx, mod, None)["error_code"] == "pe_invalid_arguments"
    assert dispatch(ctx, mod, None)["status"] == "error"
    args = params(ctx, factory(), model)
    column = next(iter(model))
    assert dispatch(ctx, mod, {})["status"] == "error"
    for bad in (
        {"model": None},
        {"model": model | {column: " "}},
        {"model": model | {column: "absent"}},
        {"model": model | {column: list(model.values())[1]}},
    ):
        result = dispatch(ctx, mod, args | bad)
        assert result["status"] == "error" and result["error_code"]
    for frame in (
        factory().iloc[:0],
        factory().drop(columns=model["event" if "event" in model else "outcome"]),
    ):
        result = direct(ctx, mod, params(ctx, frame, model))
        assert result["status"] == "error" and result["error_code"]
    assert read_analysis(ctx)["analyses"] == []


def test_wrong_order_and_dtypes(ctx):
    assert (
        direct(ctx, km, params(ctx, survival(), KM | dict(evaluation_times=[6, 4])))[
            "error_code"
        ]
        == "pe_invalid_arguments"
    )
    for dtype in ("bool", "datetime64[ns]"):
        frame = survival()
        frame["elapsed"] = frame["elapsed"].astype("int64").astype(dtype)
        assert direct(ctx, km, params(ctx, frame, KM))["error_code"] == "method_failed"
    frame = survival()
    frame["study arm"] = frame["study arm"].eq("active-arm").astype(float)
    args = params(ctx, frame, KM | dict(group_levels=[0, 1]))
    assert direct(ctx, km, args)["data"]["logrank"]["supported"]


def test_secure_input_rejects_links_pipes_and_corrupt_tables(ctx):
    args = params(ctx, scores(), CAL)
    source = ctx.workspace / TABLE
    hard = source.with_name("hard.parquet")
    symbolic = source.with_name("symbolic.parquet")
    pipe = source.with_name("pipe.parquet")
    corrupt = source.with_name("corrupt.parquet")
    os.link(source, hard)
    symbolic.symlink_to(source)
    os.mkfifo(pipe)
    corrupt.write_bytes(b"PAR1")
    for path in (hard, symbolic, pipe, corrupt):
        bad = args | {"table_path": f"tables/{path.name}"}
        assert direct(ctx, calibration, bad)["error_code"] == "method_failed"
