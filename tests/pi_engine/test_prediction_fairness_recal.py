"""Synthetic public-dispatch coverage for prediction subgroup and recalibration options."""

import json
from itertools import permutations, product

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.methods.prediction_validation import (
    _recalibration,
    evaluate_prediction_subgroups,
)

TOOL = "pe_methods_prediction_validation"
TABLE = "tables/synthetic.parquet"
VALIDATION = {
    "unit_id_column": "unit_key", "subject_id_column": "subject_key", "split_column": "split",
    "outcome_column": "flag", "probability_column": "score", "evaluation_split": "check",
    "analysis_unit": "subject", "thresholds": [0.4], "calibration_bins": 3,
}
AXIS = {"column": "group", "levels": [1, 2, None]}


@pytest.fixture
def case(tmp_path):
    index = np.arange(69)
    frame = pd.DataFrame({
        "unit_key": index, "subject_key": index, "split": "check",
        "flag": index % 2, "score": 0.15 + (index % 7) / 14,
        "group": np.repeat([1.0, 2.0, np.nan], 23),
    })
    (tmp_path / "tables").mkdir()
    ctx = ToolContext("synthetic", "test", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    return ctx, frame


def run(case, **options):
    ctx, frame = case
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    return dispatch(TOOL, {"table_path": TABLE, "model": {"validation": VALIDATION} | options}, ctx)


def published(case, result):
    assert result["status"] == "ok", result.get("error_code")
    assert result["guard"] == "passed"
    (artifact,) = result["files"]
    payload = json.loads((case[0].workspace / artifact).read_text())
    assert payload == {k: v for k, v in result["data"].items() if k != "advisories"}
    return payload


def test_closed_fairness_matches_legacy(case):
    actual = published(case, run(case, subgroups=[AXIS]))["subgroups"]["axis_1"]
    expected = evaluate_prediction_subgroups(case[1], {
        "axes": [AXIS | {"levels": [1.0, 2.0, None]}], "subgroup_input_key": "table:categories", "subgroup_unit_id_column": "link",
        **{k: v for k, v in VALIDATION.items() if k != "thresholds"},
    }).rows[1:]
    assert list(actual) == ["level_1", "level_2", "level_3"]
    for cell, reference in zip(actual.values(), expected):
        assert cell["n"] == 20
        for key in ("auroc", "brier_score", "calibration_intercept", "calibration_slope"):
            assert cell[key] == pytest.approx(getattr(reference, key))


@pytest.mark.parametrize("method", ["intercept_only", "logistic"])
def test_recalibration_matches_legacy_apparent(case, method):
    got = published(case, run(case, recalibration=method))["recalibration"]
    frame = case[1]
    ref = _recalibration(frame.flag.to_numpy(), frame.score.to_numpy(), method)
    assert got["evaluation_scope"] == "apparent_on_recalibration_cohort"
    assert got["method"] == method
    for key in ("intercept", "slope"):
        assert got[key] == pytest.approx(ref[key])
    assert got["metrics"]["brier_score"] == pytest.approx(ref["metrics"]["brier_score"])
    assert set(got["metrics"]) == set(published(case, run(case))["performance"])


def test_small_intersection_and_complements_are_suppressed(case):
    frame = case[1].assign(
        group=np.repeat(["General care", "Step-down"], [46, 23]),
        member=np.repeat([True, False, True, False], [23, 23, 19, 4]),
    )
    axes = [{"column": "group", "levels": ["General care", "Step-down"]},
            {"column": "member", "levels": [True, False]}]
    result = published(case, run((case[0], frame), subgroups=axes))["subgroups"]
    assert [cell["n"] for cell in result["intersection"].values()] == [20, 20, None, None]
    for partition in ("axis_1", "axis_2"):
        for cell in result[partition].values():
            assert cell["n"] is None and cell["auroc"] is None


def test_single_small_cell_hides_one_complement(case):
    frame = case[1].assign(group=np.repeat([1, 2, 3, 4], [20, 21, 24, 4]))
    axes = [{"column": "group", "levels": [1, 2, 3, 4]}]
    payload = published(case, run((case[0], frame), subgroups=axes))
    assert payload["performance"]["event_rate"] is not None
    assert [r["n"] for r in payload["subgroups"]["axis_1"].values()] == [None, 20, 20, None]


@pytest.mark.parametrize("sizes", [(30, 30, 1), (30, 1, 1), (20, 20, 20, 1)])
def test_tied_complements_withhold_under_permutations(case, sizes):
    ctx, source = case
    labels = ("Alpha", "Bravo", "Charlie", "Delta")[:len(sizes)]
    aliases = ("Red", "Blue", "Green", "Orange")[:len(sizes)]
    frame = source.iloc[:sum(sizes)].assign(
        alias=np.repeat(aliases, sizes), unit_alias=np.arange(sum(sizes))[::-1]
    )
    baseline = published((ctx, frame), run((ctx, frame)))["performance"]
    for renamed, reverse in product(permutations(labels), (False, True)):
        reordered = frame.assign(group=np.repeat(renamed, sizes))
        if reverse:
            reordered = reordered.iloc[::-1, ::-1]
        reordered.to_parquet(ctx.workspace / TABLE, index=False)
        group = {"column": "group", "levels": labels}
        alias = {"column": "alias", "levels": aliases[::-1]}
        for key, axes in product(
            ("unit_key", "unit_alias"), ([group], [group, alias], [alias, group])
        ):
            result = dispatch(TOOL, {
                "table_path": TABLE,
                "model": {"validation": VALIDATION | {"unit_id_column": key}, "subgroups": axes},
            }, ctx)
            payload = published((ctx, reordered), result)
            assert payload["subgroups"] == {"status": "withheld"}
            assert payload["performance"]["event_rate"] == baseline["event_rate"]
            assert payload["performance"]["mean_predicted_probability"] == pytest.approx(
                baseline["mean_predicted_probability"]
            )


def test_single_hidden_populated_margin_withholds_overall(case):
    ctx, frame = case
    frame = frame.assign(group=np.repeat([1, 2, 3, 4], [20, 21, 24, 4]), constant=True)
    axes = [{"column": "group", "levels": [1, 2, 3, 4]},
            {"column": "constant", "levels": [True, False]}]
    data = published((ctx, frame), run((ctx, frame), subgroups=axes, recalibration="intercept_only"))
    assert data["performance"] == {"status": "withheld"}
    assert not data.keys() & {"n", "events", "subject_n", "bins", "operating_points", "recalibration"}
    cells = data["subgroups"]["intersection"].values()
    assert sum(cell["event_rate"] is not None for cell in cells) == 2
    assert all(value is None for cell in data["subgroups"]["axis_2"].values() for value in cell.values())


@pytest.fixture
def singleton(case):
    ctx, frame = case
    labels = ("Alpha", "Bravo", "Synthetic singleton identifier")
    frame = frame.iloc[:61].assign(
        group=np.repeat(labels, [30, 30, 1]),
        flag=np.repeat([1, 0, 1, 0, 1], [13, 17, 17, 13, 1]),
    )
    return ctx, frame, labels


@pytest.mark.parametrize("unequal", [False, True])
def test_same_complement_in_every_roster_order(singleton, unequal):
    ctx, frame, labels = singleton
    if unequal:
        frame.loc[30, "group"] = labels[0]
    baseline = None
    for roster in [*permutations(labels), (*labels, "Unused")]:
        axis = {"column": "group", "levels": roster}
        data = published((ctx, frame), run((ctx, frame), subgroups=[axis]))
        assert data["subgroups"] == {"status": "withheld"}
        disclosed = data["performance"]
        assert disclosed["event_rate"] is not None
        if baseline is None:
            baseline = disclosed
        assert disclosed == baseline


@pytest.mark.parametrize("small_cell", [True, False], ids=["singleton", "empty"])
def test_equivalent_populated_partitions_share_disclosure(singleton, small_cell):
    ctx, frame, labels = singleton
    if not small_cell:
        frame = frame.iloc[:-1]
    names = {
        "group": labels,
        "a_alias": ("Zulu", "Yankee", "Xray"),
        "z_alias": ("Red", "Blue", "Green"),
    }
    frame = frame.assign(**{
        column: frame.group.map(dict(zip(labels, values, strict=True)))
        for column, values in names.items()
    })
    axes = {
        column: {"column": column, "levels": [*(values if small_cell else values[:2]), "Unused"]}
        for column, values in names.items()
    }
    axes["a_alias"]["levels"].reverse()
    baseline = published((ctx, frame), run((ctx, frame), subgroups=[axes["group"]]))
    if small_cell:
        assert baseline["subgroups"] == {"status": "withheld"}
        expected = {}
    else:
        expected = {
            i: cell["event_rate"]
            for i, cell in enumerate(baseline["subgroups"]["axis_1"].values())
            if cell["event_rate"] is not None
        }
    assert expected.keys() <= {0, 1}
    assert len(expected) == (0 if small_cell else 2)
    group_orders = [("a_alias",), ("z_alias",), ("group", "a_alias")]
    group_orders.extend(permutations(axes))
    for columns in group_orders:
        roster = [axes[column] for column in columns]
        # Reversing the rows also changes the first encountered cell.
        reordered = (ctx, frame.iloc[::-1])
        data = published(reordered, run(reordered, subgroups=roster))
        assert data["performance"]["event_rate"] == baseline["performance"]["event_rate"]
        if small_cell:
            assert data["subgroups"] == {"status": "withheld"}
            continue
        partitions = {f"axis_{i}": (column,) for i, column in enumerate(columns, 1)}
        if len(columns) > 1:
            partitions["intersection"] = columns
        for name, members in partitions.items():
            actual = {}
            levels = product(*(axes[column]["levels"] for column in members))
            for combination, cell in zip(
                levels, data["subgroups"][name].values(), strict=True
            ):
                if cell["event_rate"] is None:
                    assert all(value is None for value in cell.values())
                    continue
                groups = {
                    names[column].index(level)
                    for column, level in zip(members, combination, strict=True)
                }
                assert len(groups) == 1
                actual[groups.pop()] = cell["event_rate"]
            assert actual == expected


def test_recorded_subgroup_values_are_omitted_from_both_argument_copies(singleton):
    ctx, frame, labels = singleton
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    model = {"validation": VALIDATION, "subgroups": [{"column": "group", "levels": list(labels)}]}
    args = {"table_path": TABLE, "model": model}
    direct = published((ctx, frame), dispatch(TOOL, args, ctx))
    recorded = published((ctx, frame), dispatch_recorded(TOOL, args, ctx))
    assert direct == recorded
    assert model["subgroups"][0]["levels"] == list(labels)
    raw = (ctx.workspace / "receipts" / "analysis_calls.json").read_text()
    assert all(label not in raw for label in labels)
    (call,) = json.loads(raw)["analyses"]
    for key in ("arguments", "effective_arguments"):
        assert call[key]["model"]["subgroups"] == [{"column": "group"}]
        assert call[key]["table_path"] == TABLE
    replay = dispatch(TOOL, call["effective_arguments"], ctx)
    assert (replay["error_code"], replay["files"]) == ("pe_invalid_arguments", [])


def test_labels_use_declared_positions_without_egress(case):
    labels = ["2000-01-01", "1000000000", "synthetic identifier"]
    frame = case[1].assign(group=pd.Categorical(np.repeat(labels, 23), categories=[*labels, "unused"]))
    got = published(case, run((case[0], frame), subgroups=[{"column": "group", "levels": labels}]))
    assert set(got["subgroups"]["axis_1"]) == {"level_1", "level_2", "level_3"}
    assert all(label not in json.dumps(got) for label in labels)


@pytest.mark.parametrize("options", [
    {"subgroups": []},
    {"subgroups": [{"column": "group"}]},
    {"subgroups": [{"column": "group", "levels": [1, 1.0]}]},
    {"subgroups": [{"column": "group", "levels": [" "]}]},
    {"subgroups": [{"column": "flag", "levels": [0, 1]}]},
    {"subgroups": [AXIS, AXIS]},
    {"subgroups": [{"column": c, "levels": list(range(20))} for c in ("group", "other")]},
    {"recalibration": " "},
    {"recalibration": {"method": "logistic"}},
], ids=["empty", "partial", "duplicate", "blank", "role", "axis", "grid-cap", "bad-method", "wrong-type"])
def test_invalid_declaration_has_no_artifact(case, options):
    result = run(case, **options)
    assert (result["error_code"], result["files"]) == ("pe_invalid_arguments", [])
    assert "declared columns must exist" not in str(result["data"])
    assert not list((case[0].workspace / "results").glob("*.json"))


@pytest.mark.parametrize("problem", ["undeclared", "timestamp", "empty", "split", "corrupt"])
def test_invalid_input_has_no_artifact(case, problem):
    ctx, frame = case
    if problem == "undeclared":
        frame = frame.assign(group=True)
    elif problem == "timestamp":
        frame = frame.assign(group=pd.Timestamp("2000-01-01"))
    elif problem == "empty":
        frame = frame.iloc[:0]
    elif problem == "split":
        frame = frame.assign(split="other")
    if problem == "corrupt":
        (ctx.workspace / TABLE).write_bytes(b"PAR1")
        result = dispatch(TOOL, {"table_path": TABLE, "model": {"validation": VALIDATION, "subgroups": [AXIS]}}, ctx)
    else:
        result = run((ctx, frame), subgroups=[AXIS])
    assert result["status"] == "error" and result["files"] == []
    assert not list((ctx.workspace / "results").glob("*.json"))


def test_encounter_cells_require_distinct_subject_support(case):
    ctx, frame = case
    repeated = frame.index < 23
    frame.loc[repeated, "subject_key"] = 0
    frame = frame.assign(group=np.repeat([1, 2, 3], 23))
    frame.to_parquet(ctx.workspace / TABLE, index=False)
    model = {"validation": VALIDATION | {"analysis_unit": "encounter"},
             "subgroups": [{"column": "group", "levels": [1, 2, 3]}]}
    result = dispatch(TOOL, {"table_path": TABLE, "model": model}, ctx)
    payload = published(case, result)
    assert payload["subgroups"] == {"status": "withheld"}
    assert payload["performance"]["event_rate"] is not None


def test_logistic_separation_returns_typed_unavailability(case):
    frame = case[1].assign(score=np.where(case[1].flag == 1, 0.9, 0.1))
    result = published(case, run((case[0], frame), recalibration="logistic"))["recalibration"]
    assert result["status"] == "not_estimable_perfect_separation"
    assert set(result) == {"method", "status", "evaluation_scope"}


@pytest.mark.parametrize("method", ["intercept_only", "logistic"])
def test_recalibration_fit_and_transform_use_declared_clipping(case, method):
    ctx, frame = case
    frame = frame.assign(score=frame.score / 2)
    epsilon = 0.49
    validation = VALIDATION | {"calibration_logit_epsilon": epsilon}
    data = published((ctx, frame), run((ctx, frame), validation=validation, recalibration=method))
    assert data["performance"]["calibration_status"] == "not_estimable_constant_probability"
    recal = data["recalibration"]
    if method == "logistic":
        assert recal["status"] == "not_estimable_constant_probability"
        assert "metrics" not in recal
    else:
        rate = data["performance"]["event_rate"]
        assert recal["status"] == "estimated"
        assert recal["intercept"] == pytest.approx(logit(rate) - logit(epsilon))
        assert recal["metrics"]["mean_predicted_probability"] == pytest.approx(rate)


def test_post_recalibration_metrics_use_declared_clipping(case):
    ctx, frame = case
    frame = frame.assign(
        score=np.where(frame.index % 2, 0.48, 0.50),
        flag=(frame.index % 3 == 0).astype(int),
    )
    validation = VALIDATION | {"calibration_logit_epsilon": 0.49}
    data = published((ctx, frame), run((ctx, frame), validation=validation, recalibration="logistic"))
    recal = data["recalibration"]
    assert recal["status"] == "estimated"
    assert recal["metrics"]["calibration_status"] == "not_estimable_constant_probability"
