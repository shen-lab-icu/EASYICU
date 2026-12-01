"""Exercise discovery export and adjustment checks through recorded Pi tools."""

from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import ToolResult
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from test_discovery_handoff import FREEZE, ctx as ctx, generate, register, spec
from test_m1c_results import COMPLETE_MANUSCRIPT

BUILD = "pe_data_build_table"
EXPORT = "pe_export_package"
RECEIPT = "receipts/deliverables.json"


def call(ctx, tool, **args):
    result = dispatch_recorded(tool, args, ctx)
    assert result["status"] == "ok", result.get("error_code")
    assert result["guard"] == "passed"
    return result


@pytest.fixture
def builder(monkeypatch):
    def populate(params, ctx):
        relative = f"tables/{params.name}.parquet"
        path = ctx.workspace / relative
        path.parent.mkdir(exist_ok=True)
        rng = np.random.default_rng(14)
        data = {key: rng.normal(size=80) for key in ("age", "hr", "temp")}
        data["height"] = 170 + data["age"] + rng.normal(size=80)
        data["sex"] = rng.integers(0, 2, size=80)
        names = tools_data._output_names(params.concepts)
        frame = pd.DataFrame(
            {
                name: data[column.key]
                for name, column in zip(names, params.concepts, strict=True)
            }
        )
        with tools_data._stage_table(frame, path, landmark_hours=params.landmark_hours):
            pass
        return ToolResult(
            status="ok", summary="Synthetic table built.", files=[relative]
        )

    monkeypatch.setattr(
        tools_data,
        "TOOLS",
        tuple(
            replace(tool, run=populate) if tool.name == BUILD else tool
            for tool in tools_data.TOOLS
        ),
    )


def build(ctx, design, **changes):
    columns = [design["exposure"], design["outcome"]]
    columns.extend(
        {k: v for k, v in c.items() if k != "adjustment"} for c in design["covariates"]
    )
    directory = design["method"]["arguments"]["table_path"]
    arguments = {
        "name": directory.removeprefix("tables/").removesuffix(".parquet"),
        "population": design["population"],
        "concepts": columns,
        "landmark_hours": design.get("index_time", {}).get("landmark_hours"),
    }
    return call(ctx, BUILD, **(arguments | changes))


def fit(ctx, design, digest, **changes):
    args = design["method"]["arguments"] | {
        "idea_id": design["idea_id"],
        "spec_hash": digest,
    }
    return dispatch_recorded(design["method"]["tool"], args | changes, ctx)


def freeze_handoff(ctx, request, table):
    idea, source = generate(ctx, request)
    assert register(ctx, idea)["status"] == "ok"
    design = spec(idea)
    design["method"]["arguments"]["table_path"] = f"tables/{table}.parquet"
    digest = call(ctx, FREEZE, **design)["data"]["sha256"]
    return design, source, digest


def prepare_handoff(ctx, design, source, digest):
    build(ctx, design)
    result = fit(ctx, design, digest)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"]["discovery"]["status"] == "frozen"
    (figure,) = [path for path in result["files"] if path.startswith("figures/")]
    return design["idea_id"], source, figure, result["data"]["estimates"]


def manuscript(ctx, figures, estimates):
    call(
        ctx,
        "pe_results_record",
        question="Synthetic measurements",
        database="eicu",
        figures=figures,
        estimates=estimates,
    )
    folder = ctx.workspace / "manuscript"
    folder.mkdir(exist_ok=True)
    (folder / "manuscript.md").write_text(COMPLETE_MANUSCRIPT)
    (folder / "manuscript.pdf").write_bytes(b"%PDF synthetic")
    (folder / "references.bib").write_text("% Synthetic bibliography")


def matrix(ctx):
    return json.loads((ctx.workspace / "receipts/readiness.json").read_bytes())


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("source_missing", "handoff_missing"),
        ("source_swapped", "handoff_mismatch"),
        ("source_truncated", "handoff_mismatch"),
        ("figure_missing", "figure_missing"),
        ("figure_swapped", "figure_mismatch"),
        ("receipt_swapped", "figure_mismatch"),
        ("receipt_truncated", "figure_mismatch"),
        ("figure_unregistered", "figure_unregistered"),
        ("figure_symlink", "figure_mismatch"),
        ("figure_hardlink", "figure_mismatch"),
        ("figure_fifo", "figure_mismatch"),
    ],
)
def test_export_refuses_bad_discovery_evidence(ctx, builder, fault, code):
    first = freeze_handoff(ctx, "first", "first")
    if fault in {"figure_swapped", "receipt_swapped"}:
        second = freeze_handoff(ctx, "second", "second")
    _, source, figure, estimates = prepare_handoff(ctx, *first)
    manuscript(ctx, [figure], estimates)
    image = ctx.workspace / figure
    if fault == "source_missing":
        source.unlink()
    elif fault == "source_swapped":
        other = replace(ctx, source=ctx.source | {"engine_commit_sha": "different"})
        _, unrelated = generate(other, "unrelated")
        source.write_bytes(unrelated.read_bytes())
    elif fault == "source_truncated":
        source.write_bytes(b"{")
    elif fault == "figure_missing":
        image.unlink()
    elif fault == "figure_swapped":
        _, _, another, _ = prepare_handoff(ctx, *second)
        image.write_bytes((ctx.workspace / another).read_bytes() + b"changed")
    elif fault == "receipt_swapped":
        _, _, another, _ = prepare_handoff(ctx, *second)
        first, second = sorted((ctx.private_dir / "discovery_figures").glob("*.json"))
        if json.loads(first.read_bytes())["path"] == another:
            first, second = second, first
        first.write_bytes(second.read_bytes())
        image.write_bytes((ctx.workspace / another).read_bytes())
    elif fault == "receipt_truncated":
        (receipt,) = (ctx.private_dir / "discovery_figures").glob("*.json")
        receipt.write_bytes(b"{")
    elif fault == "figure_unregistered":
        (receipt,) = (ctx.private_dir / "discovery_figures").glob("*.json")
        receipt.unlink()
    elif fault == "figure_fifo":
        import os

        image.unlink()
        os.mkfifo(image)
    else:
        other = ctx.workspace / "copy.png"
        other.write_bytes(image.read_bytes())
        image.unlink()
        if fault == "figure_symlink":
            image.symlink_to(other)
        else:
            image.hardlink_to(other)
    result = dispatch_recorded(EXPORT, {}, ctx)
    assert result["status"] == "error"
    assert result["error_code"] == f"discovery_{code}"
    assert matrix(ctx)["gates"]["export_scan"] == "blocked"
    assert not (ctx.workspace / RECEIPT).exists()
    assert not (ctx.workspace / "deliverables/result_tables.json").exists()


def test_export_preserves_each_exploratory_handoff_and_recovers_after_refusal(
    ctx, builder
):
    initial = freeze_handoff(ctx, "first", "first")
    followup = freeze_handoff(ctx, "second", "second")
    first, source, a, estimates = prepare_handoff(ctx, *initial)
    second, _, b, other = prepare_handoff(ctx, *followup)
    manuscript(ctx, [a, b], estimates + other)
    raw = source.read_bytes()
    source.unlink()
    assert (
        dispatch_recorded(EXPORT, {}, ctx)["error_code"] == "discovery_handoff_missing"
    )
    source.write_bytes(raw)
    result = call(ctx, EXPORT)
    assert result["data"]["analysis_status"] == "completed"
    expected = {
        idea: {
            "claim_ceiling": "exploratory",
            "limits": "No confirmatory, causal, or transportability claim.",
            "figures": {figure: "primary_result"},
        }
        for idea, figure in [(first, a), (second, b)]
    }
    assert result["data"]["discovery"] == expected
    saved = json.loads((ctx.workspace / RECEIPT).read_bytes())
    assert saved["discovery"] == expected
    assert matrix(ctx)["gates"]["export_scan"] == "pending"


@pytest.mark.parametrize("same_handoff", [False, True])
def test_export_requires_estimates_from_the_attempt_that_produced_the_figure(
    ctx, builder, same_handoff
):
    prepared = freeze_handoff(ctx, "selected", "selected")
    design, _, digest = prepared
    _, _, figure, _ = prepare_handoff(ctx, *prepared)
    if same_handoff:
        estimates = fit(ctx, design, digest)["data"]["estimates"]
    else:
        exploratory = spec("exploratory")
        arguments = exploratory["method"]["arguments"]
        build(ctx, exploratory)
        estimates = call(ctx, exploratory["method"]["tool"], **arguments)["data"][
            "estimates"
        ]
    manuscript(ctx, [figure], estimates)
    result = dispatch_recorded(EXPORT, {}, ctx)
    assert result["error_code"] == "discovery_estimate_mismatch"
    assert result["guard"] == "passed"
    assert matrix(ctx)["gates"]["export_scan"] == "blocked"
    assert not (ctx.workspace / RECEIPT).exists()
    assert not (ctx.workspace / "deliverables/result_tables.json").exists()


def test_export_uses_only_the_selected_handoff_and_recorded_figure(ctx, builder):
    selected = freeze_handoff(ctx, "selected", "selected")
    freeze_handoff(ctx, "unused", "unused")
    idea, _, figure, estimates = prepare_handoff(ctx, *selected)
    unused_figure = "figures/unused.png"
    manuscript(ctx, [figure], estimates)
    result = call(ctx, EXPORT)
    assert result["data"]["analysis_status"] == "completed"
    assert set(result["data"]["discovery"]) == {idea}
    assert result["data"]["discovery"][idea]["figures"] == {figure: "primary_result"}

    (ctx.workspace / unused_figure).write_bytes((ctx.workspace / figure).read_bytes())
    assert call(ctx, EXPORT)["data"]["discovery"] == result["data"]["discovery"]
    receipt = json.loads((ctx.workspace / RECEIPT).read_bytes())
    assert {
        row["path"] for row in receipt["files"] if row["path"].startswith("figures/")
    } == {figure}


def test_export_requires_explicit_selection_of_the_producing_figure(ctx, builder):
    selected = freeze_handoff(ctx, "selected", "selected")
    _, _, _, estimates = prepare_handoff(ctx, *selected)
    manuscript(ctx, [], estimates)
    result = dispatch_recorded(EXPORT, {}, ctx)
    assert result["guard"] == "passed"
    assert result["error_code"] == "discovery_figure_missing"
    assert not (ctx.workspace / RECEIPT).exists()


def test_export_accepts_a_frozen_fit_submitted_by_spec_digest(ctx, builder):
    design, _, digest = freeze_handoff(ctx, "selected", "selected")
    build(ctx, design)
    result = fit(ctx, design, digest, idea_id=None)
    assert result["data"]["discovery"]["status"] == "frozen"
    manuscript(ctx, result["files"], result["data"]["estimates"])
    exported = call(ctx, EXPORT)["data"]
    assert exported["analysis_status"] == "completed"
    assert set(exported["discovery"]) == {design["idea_id"]}


@pytest.mark.parametrize(
    ("receipt_state", "expected"),
    [
        ("estimate_changed", "discovery_estimate_mismatch"),
        ("producer_duplicated", "discovery_figure_mismatch"),
        ("producer_missing", "discovery_figure_unregistered"),
        ("journal_truncated", "discovery_estimate_mismatch"),
    ],
)
def test_export_requires_complete_and_unique_recorded_evidence(
    ctx, builder, receipt_state, expected
):
    selected = freeze_handoff(ctx, "selected", "selected")
    _, _, figure, estimates = prepare_handoff(ctx, *selected)
    if receipt_state == "estimate_changed":
        estimates[0]["estimate"] += 1
    manuscript(ctx, [figure], estimates)
    path = ctx.workspace / "receipts/analysis_calls.json"
    if receipt_state == "journal_truncated":
        path.write_bytes(b"{")
    elif receipt_state in {"producer_duplicated", "producer_missing"}:
        journal = read_analysis(ctx)
        (producer,) = journal["analyses"]
        journal["analyses"] = (
            [producer, producer] if receipt_state == "producer_duplicated" else []
        )
        path.write_text(json.dumps(journal))
    result = dispatch_recorded(EXPORT, {}, ctx)
    assert result["guard"] == "passed"
    assert result["error_code"] == expected
    assert not (ctx.workspace / RECEIPT).exists()


def window(start, end):
    return {"start_hours": start, "end_hours": end}


def adjusted():
    design = spec(
        "synthetic_adjustment", index_time={"anchor": "landmark", "landmark_hours": 6}
    )
    design["covariates"] = [
        {
            "key": "hr",
            "adjustment": "required",
            "window": window(0, 6),
            "aggregation": "mean",
        },
        {
            "key": "temp",
            "adjustment": "optional",
            "window": window(0, 4),
            "aggregation": "mean",
        },
    ]
    design["method"]["arguments"]["model"]["covariates"] += ["hr"]
    return design


@pytest.mark.parametrize(
    "fault", ["required", "post_baseline", "unverified", "wrong_order", "blank"]
)
def test_freeze_refuses_invalid_adjustment_design_before_writes(ctx, fault):
    design = adjusted()
    column = design["covariates"][0]
    if fault == "required":
        design["method"]["arguments"]["model"]["covariates"].remove("hr")
        expected = "adjustment_required_missing"
    elif fault == "post_baseline":
        column["window"]["end_hours"] = 7
        expected = "adjustment_post_baseline"
    elif fault == "unverified":
        column.pop("aggregation")
        column.pop("window")
        expected = "adjustment_window_unverified"
    elif fault == "wrong_order":
        column["window"] = window(6, 1)
        expected = "pe_invalid_arguments"
    else:
        column["adjustment"] = ""
        expected = "pe_invalid_arguments"
    result = dispatch_recorded(FREEZE, design, ctx)
    assert result["status"] == "error" and result["error_code"] == expected
    assert not (ctx.workspace / "results/specs/synthetic_adjustment.json").exists()


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("required", "required_missing"),
        ("absent", "measurement_missing"),
        ("post_baseline", "post_baseline"),
        ("outside_window", "outside_window"),
        ("optional_late", "post_baseline"),
        ("duplicate", "invalid_terms"),
        ("wrong_idea", "protocol_mismatch"),
        ("wrong_table", "protocol_mismatch"),
        ("missing_build", "metadata_missing"),
        ("null_model", "metadata_missing"),
        ("untimed", "window_unverified"),
    ],
)
def test_runtime_refuses_before_fitting(ctx, builder, fault, expected):
    design = adjusted()
    digest = call(ctx, FREEZE, **design)["data"]["sha256"]
    actual = deepcopy(design)
    changes = {}
    model = deepcopy(design["method"]["arguments"]["model"])
    if fault == "required":
        model["covariates"].remove("hr")
    elif fault == "absent":
        actual["covariates"].pop(0)
    elif fault == "post_baseline":
        actual["covariates"][0]["window"] = window(1, 7)
    elif fault == "outside_window":
        actual["covariates"][0]["window"] = window(-1, 6)
        actual["covariates"][0]["window"]["pre_icu"] = "user_specified"
    elif fault == "optional_late":
        model["covariates"].append("temp")
        actual["covariates"][1]["window"] = window(2, 7)
    elif fault == "duplicate":
        model["covariates"].append("hr")
    elif fault == "wrong_idea":
        changes["idea_id"] = "unrelated"
    elif fault == "wrong_table":
        changes["table_path"] = "tables/unrelated.parquet"
    elif fault == "null_model":
        model = None
    elif fault == "untimed":
        actual["covariates"][0].pop("window")
        actual["covariates"][0].pop("aggregation")
    if fault != "missing_build":
        build(ctx, actual)
    result = fit(ctx, design, digest, model=model, **changes)
    assert (
        result["status"] == "error" and result["error_code"] == f"adjustment_{expected}"
    )
    assert not read_analysis(ctx)["analyses"]
    assert not list((ctx.workspace / "figures").glob("*.png"))


@pytest.mark.parametrize("include_optional", [False, True])
def test_required_and_optional_covariates_reach_the_frozen_fit(
    ctx, builder, include_optional
):
    design = adjusted()
    if include_optional:
        design["method"]["arguments"]["model"]["covariates"].append("temp")
    digest = call(ctx, FREEZE, **design)["data"]["sha256"]
    build(ctx, design)
    result = fit(ctx, design, digest)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"]["discovery"]["status"] == "frozen"
    fitted = {row["label"] for row in result["data"]["estimates"]}
    assert "hr" in fitted
    assert ("temp" in fitted) is include_optional


@pytest.mark.parametrize(
    ("native_origin", "table_hours", "expected"),
    [
        ("admission", None, "adjustment_risk_set_mismatch"),
        ("admission", 6, "adjustment_risk_set_mismatch"),
        ("landmark", 8, "adjustment_risk_set_mismatch"),
        ("landmark", 6, None),
        ("landmark", "unreadable", "adjustment_metadata_missing"),
    ],
)
def test_adjusted_fit_requires_agreement_on_the_risk_set_origin(
    ctx, builder, native_origin, table_hours, expected
):
    design = adjusted()
    design["outcome"] = {"key": "sex"}
    design["method"]["tool"] = "pe_methods_logistic"
    design["method"]["arguments"]["model"].update(outcome="sex", risk_set=native_origin)
    digest = call(ctx, FREEZE, **design)["data"]["sha256"]
    if table_hours == "unreadable":
        build(ctx, design)
        path = ctx.workspace / design["method"]["arguments"]["table_path"]
        path.write_bytes(b"incomplete Parquet")
    else:
        build(ctx, design, landmark_hours=table_hours)

    result = fit(ctx, design, digest)
    assert result["guard"] == "passed"
    if expected:
        assert result["status"] == "error" and result["error_code"] == expected
        assert not read_analysis(ctx)["analyses"]
        assert not list((ctx.workspace / "figures").glob("*.png"))
    else:
        assert result["status"] == "ok"
        assert result["data"]["discovery"]["status"] == "frozen"
