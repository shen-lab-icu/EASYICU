"""Synthetic parity and disclosure tests. Estimator tolerance rel=1e-6, abs=1e-9."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_figure_file, guard_output
from easyicu.pi_engine.methods_ext.m_q_association import METHODS
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis

METHOD = {method["key"]: method for method in METHODS}
SCOPE = [
    "arm",
    "covar_a",
    "covar_b",
    "binary_flag",
    "event_total",
    "severity",
    "site_group",
]
COMMON = dict(
    table_path="tables/synthetic.parquet",
    exposure="arm",
    covariates=["covar_a", "covar_b"],
    cohort_columns=SCOPE,
)
PARITY = {
    "ladder": ("multiple_adjustment", dict(outcome="binary_flag", minimal=["covar_a"])),
    "poisson": (
        "count_outcome",
        dict(
            outcome="event_total",
            family="poisson",
            offset_scale="exposure",
            offset_column="observed_hours",
        ),
    ),
    "nb": (
        "count_outcome",
        dict(
            outcome="event_total",
            family="negative_binomial",
            offset_scale="log_offset",
            offset_column="log_observed",
        ),
    ),
    "ordinal": ("proportional_odds", dict(outcome="severity", levels=["2", "1", "0"])),
    "free": (
        "free_days",
        dict(
            intervals_column="support_episodes",
            event_hours_column="event_hours",
            followup_hours_column="tracked_hours",
            support_concepts=["mech_vent"],
            horizon_days=2,
            death_score=-1,
        ),
    ),
    "interaction": (
        "effect_modification",
        dict(
            outcome="binary_flag",
            modifier="site_group",
            levels=["North Wing", "South-Wing", "West Wing"],
        ),
    ),
}
REFERENCE = Path(__file__).parent / "fixtures" / "x156" / "q_reference.json"


def synthetic_frame():
    rng = np.random.default_rng(78132)
    n = 620
    arm = np.arange(n) % 2
    group = rng.integers(0, 3, n)
    a = rng.normal(0.55 * arm)
    b = rng.normal(0.2 * a)
    linear = 0.4 * arm + 0.3 * a - 0.18 * b
    binary = rng.binomial(1, 1 / (1 + np.exp(-linear - 0.4 * arm * (group == 1))))
    severity = np.digitize(linear + rng.logistic(size=n), [-0.4, 1.0]).astype(float)
    duration = rng.uniform(0.6, 3.1, n)
    mean = np.exp(linear) * duration
    counts = rng.poisson(rng.gamma(2.5, mean / 2.5))
    status = np.digitize(linear + rng.logistic(size=n), [-1.1, -0.15, 0.85])
    intervals = {
        0: [[-6.0, 12.0], [8.0, 18.0]],
        1: [[-1.0, 31.0], [19.0, 55.0]],
        2: [[2.0, 8.0], [6.0, 12.0]],
        3: [],
    }
    frame = pd.DataFrame(
        dict(
            arm=arm.astype(float),
            covar_a=a,
            covar_b=b,
            binary_flag=binary.astype(bool),
            event_total=counts,
            severity=severity,
            observed_hours=duration,
            log_observed=np.log(duration),
            site_group=np.array(["North Wing", "South-Wing", "West Wing"])[group],
            support_episodes=[intervals[level] for level in status],
            event_hours=np.where(status == 0, 16.0, np.nan),
            tracked_hours=np.where(status == 0, 16.0, 48.0),
        )
    )
    frame.loc[[2, 13, 27], "covar_b"] = np.nan
    return frame


@pytest.fixture
def frame():
    return synthetic_frame()


@pytest.fixture
def ctx(tmp_path, frame):
    (tmp_path / "tables").mkdir()
    frame.to_parquet(tmp_path / COMMON["table_path"], index=False)
    return ToolContext(
        "test_session",
        "test_run",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )


def run(case, ctx, **overrides):
    key, spec = PARITY[case]
    result = METHOD[key]["run"](ctx, {**COMMON, **spec, **overrides})
    return result.model_dump(mode="json", exclude_none=True)


def guarded(case, ctx, **overrides):
    result, verdict = guard_output(run(case, ctx, **overrides), ctx)
    assert verdict == "passed", (case, result.get("error_code"))
    return result


def effects(data):
    return [
        [row["estimate"], row["ci_low"], row["ci_high"]] for row in data["estimates"]
    ]


def test_legacy_parity_and_linked_case_counts(ctx):
    reference = json.loads(REFERENCE.read_text())
    links = set()
    for case in PARITY:
        payload = guarded(case, ctx)
        assert payload["status"] == "ok", (case, payload.get("error_code"))
        data = payload["data"]
        ref = reference[case]
        links.add(data["cohort"])
        assert data["claim_ceiling"] == "analysis_only"
        assert np.asarray(effects(data)) == pytest.approx(
            np.asarray(ref["effects"]), rel=1e-6, abs=1e-9
        )
        assert [row["n"] for row in data["estimates"]] == ref["n"]
        if "dispersion" in ref:
            assert data["dispersion"] == pytest.approx(
                ref["dispersion"], rel=1e-6, abs=1e-9
            )
        if "score" in ref:
            score = (
                data["interaction"]
                if case == "interaction"
                else data["proportional_odds"]
            )
            assert score["p_value"] == pytest.approx(ref["score"], rel=1e-6, abs=1e-9)
        if "distribution" in ref:
            assert [
                [label.removeprefix("Level "), n]
                for label, n in data["tables"][0]["rows"]
            ] == ref["distribution"]
        if case == "free":
            assert {key: data["derivation"][key] for key in ref["quartiles"]} == ref[
                "quartiles"
            ]
        if case in {"ordinal", "free", "interaction"}:
            assert len(payload["files"]) == 1
            figure = ctx.workspace / payload["files"][0]
            assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert guard_figure_file(figure)[1] == "passed"
    assert len(links) == 1


@pytest.mark.parametrize("method", METHODS, ids=lambda method: method["key"])
@pytest.mark.parametrize("params", [None, {}, {"table_path": " "}])
def test_malformed_params_are_guard_safe(ctx, method, params):
    payload = method["run"](ctx, params).model_dump(mode="json", exclude_none=True)
    result, verdict = guard_output(payload, ctx)
    assert (result["status"], result["error_code"], verdict) == (
        "error",
        "pe_invalid_arguments",
        "passed",
    )
    assert result["data"] == {} and not result["files"]


@pytest.mark.parametrize(
    ("case", "column", "replacement"),
    [
        ("ladder", "binary_flag", False),
        ("poisson", "event_total", 0),
        ("ordinal", "severity", 0.0),
        ("free", "event_hours", np.nan),
        ("interaction", "site_group", "North Wing"),
    ],
)
def test_sparse_data_is_suppressed_before_model_or_artifact(
    ctx, frame, case, column, replacement
):
    if case == "free":
        frame.loc[:, "tracked_hours"] = 48.0
        frame.loc[frame["event_hours"].notna().cumsum().gt(4), column] = replacement
    else:
        frame.loc[frame.index[4:], column] = replacement
    frame.to_parquet(ctx.workspace / COMMON["table_path"], index=False)
    free_score = {"death_score": 0} if case == "free" else {}
    result = guarded(case, ctx, **free_score)
    assert result["error_code"] == "small_cell"
    assert result["data"] == {} and result["files"] == []
    assert not (ctx.workspace / "figures").exists()


@pytest.mark.parametrize(
    ("case", "changes"),
    [
        ("ladder", {"minimal": ["covar_a", "covar_b"]}),
        ("ladder", {"minimal": ["covar_a", "covar_a"]}),
        ("ladder", {"cohort_columns": ["arm", "arm"]}),
        ("poisson", {"offset_scale": "unit_exposure"}),
        ("poisson", {"offset_column": None}),
        ("ordinal", {"levels": ["0", "1", "1"]}),
        ("free", {"horizon_days": True}),
        ("free", {"cohort_columns": ["event_hours"]}),
        ("interaction", {"levels": ["North Wing", " "]}),
    ],
)
def test_invalid_declarations_fail_before_table_access(ctx, case, changes):
    (ctx.workspace / COMMON["table_path"]).unlink()
    assert guarded(case, ctx, **changes)["error_code"] == "pe_invalid_arguments"


@pytest.mark.parametrize(
    ("case", "column", "value"),
    [
        ("ladder", "covar_b", pd.Timestamp("2021-01-01")),
        ("poisson", "observed_hours", 0.0),
        ("poisson", "observed_hours", np.nan),
        ("poisson", "event_total", 1.25),
        ("ordinal", "severity", "undeclared"),
        ("free", "tracked_hours", 3.0),
        ("free", "support_episodes", None),
        ("interaction", "site_group", "unlisted"),
    ],
)
def test_invalid_model_inputs_return_fixed_errors(ctx, frame, case, column, value):
    frame[column] = value
    frame.to_parquet(ctx.workspace / COMMON["table_path"], index=False)
    assert guarded(case, ctx)["error_code"] == "association_not_estimable"


def test_keeps_declared_ordinal_direction_and_refuses_partial_levels(ctx):
    forward = guarded("ordinal", ctx)["data"]
    reverse = guarded("ordinal", ctx, levels=["0", "1", "2"])["data"]
    assert effects(forward)[0][0] * effects(reverse)[0][0] == pytest.approx(1, rel=1e-5)
    assert [row[0] for row in forward["tables"][0]["rows"]] == [
        "Level 2",
        "Level 1",
        "Level 0",
    ]
    assert (
        guarded("ordinal", ctx, levels=["2", "1", "0", "3"])["error_code"]
        == "small_cell"
    )


def test_explicit_unit_exposure_and_generation_binding(ctx, frame):
    params = dict(offset_scale="unit_exposure", offset_column=None)
    first = guarded("poisson", ctx, **params)["data"]
    assert first["offset"] == {"scale": "unit_exposure"}
    assert (
        guarded("poisson", ctx, cohort_columns=list(reversed(SCOPE)), **params)["data"][
            "cohort"
        ]
        == first["cohort"]
    )
    frame.to_parquet(ctx.workspace / COMMON["table_path"], index=False)
    assert guarded("poisson", ctx, **params)["data"]["cohort"] != first["cohort"]
    other = replace(ctx, run_id="different_run")
    assert (
        guarded("poisson", other, **params)["data"]["cohort"]
        != guarded("poisson", ctx, **params)["data"]["cohort"]
    )


@pytest.mark.parametrize(
    "kind", ["missing", "empty", "corrupt", "symlink", "hardlink", "fifo"]
)
def test_storage_errors_do_not_expose_rows(ctx, frame, kind):
    import os

    path = ctx.workspace / COMMON["table_path"]
    original = path.with_name("original.parquet")
    path.rename(original)
    if kind == "empty":
        frame.iloc[0:0].to_parquet(path, index=False)
    elif kind == "corrupt":
        path.write_bytes(b"PAR1")
    elif kind == "symlink":
        path.symlink_to(original)
    elif kind == "hardlink":
        path.hardlink_to(original)
    elif kind == "fifo":
        os.mkfifo(path)
    code = "small_cell" if kind == "empty" else "association_not_estimable"
    assert guarded("ladder", ctx)["error_code"] == code


def test_recorded_extension_dispatch_uses_the_linked_cohort(ctx):
    case = "interaction"
    key, spec = PARITY[case]
    (ctx.workspace / "receipts").mkdir()
    arguments = {"method": key, "params": {**COMMON, **spec}}
    result = dispatch_recorded("pe_methods_ext", arguments, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    direct = guarded(case, ctx)["data"]
    assert result["data"]["cohort"] == direct["cohort"]
    assert effects(result["data"]) == effects(direct)
    journal = read_analysis(ctx)
    (receipt,) = journal["analyses"]
    assert receipt["arguments"] == arguments
    assert len(receipt["estimates"]) == len(direct["estimates"])
