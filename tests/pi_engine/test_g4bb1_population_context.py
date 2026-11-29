import json
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import receipts, tools_data, tools_results
from easyicu.pi_engine import guard, registry
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext

BUILD = "pe_data_build_table"


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "miiv_demo", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    stays = list(range(60))
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda *_: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda *_: "stay_id")
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *_: (stays, {"source_icu_stays": {"n": len(stays)}}),
    )

    def landmark(table, flow, *_):
        flow["landmark"] = {"n": len(table), "excluded": 0}
        return table, None

    def load(column, database, source, id_col, selected, **kwargs):
        flags = [
            item >= 13 if column.key == "sep3" else item >= 54 for item in selected
        ]
        return pd.DataFrame({id_col: selected, column.key: flags}), None

    monkeypatch.setattr(tools_data, "_landmark_cohort", landmark)
    monkeypatch.setattr(tools_data, "_landmark_followup", lambda *_: {})
    monkeypatch.setattr(tools_data, "_load_column", load)
    return ctx


def criterion(key, action, end):
    return {
        "action": action,
        "key": key,
        "window": {"start_hours": 0, "end_hours": end},
        "missing_policy": "complete_case",
    }


def build(ctx, name="trial", end=6):
    return receipts.dispatch_recorded(
        BUILD,
        {
            "name": name,
            "concepts": [{"key": "age"}],
            "landmark_hours": 6,
            "population": {
                "criteria": [
                    criterion("sep3", "include", end),
                    criterion("rrt", "exclude", 6),
                ],
            },
        },
        ctx,
    )


def methods(ctx):
    document = ResultsDocument(
        question="Synthetic trial",
        database="miiv_demo",
        cohort_flow=[],
        definitions=[],
        estimates=[],
    )
    return tools_results._recorded_methods(document, ctx, {"analysis_status": []})


def test_time_zero_bounds_eligibility_and_is_rendered(synthetic):
    late = build(synthetic, end=12)
    assert late["error_code"] == "pe_criterion_window"
    assert not (synthetic.workspace / "tables/trial.parquet").exists()
    valid = build(synthetic)
    assert valid["status"] == "ok", valid
    record = valid["data"]["population_context"]
    assert record["time_zero"] == {
        "anchor": "icu_landmark",
        "time_zero_hours": 6.0,
        "binding_policy": "candidate",
    }
    # S2805/LB-16b: landmark records include concept provenance and time-zero definitions.
    age = record["variables"]["age"]
    assert (age["dtype"], age["role"], age["source_concept"]) == (
        "bool",
        "concept",
        "age",
    )
    assert set(record["definitions"]) == {
        "tte_eligibility_order@1",
        "tte_anchor@1",
        "tte_time_zero@1",
        "tte_strategy_assignment@1",
        "tte_followup_origin@1",
    }
    text = methods(synthetic)
    assert "tte_anchor@1" in text and "Hernán" in text
    assert "candidate" in text and "with strategy assignment" not in text


def test_protocol_order_and_suppression(synthetic, monkeypatch):
    monkeypatch.setattr(
        tools_data,
        "_screen_dialysis",
        lambda stays, *_: (stays, {"status": "unavailable", "used": []}),
    )
    result = build(synthetic)
    assert result["status"] == "ok", result
    record = result["data"]["population_context"]
    assert record["dialysis"]["kind"] == "not_typed"
    assert record["cohort_size"] == {"rounded_n": 40, "suppressed": False}
    criteria = record["population"]["criteria"]
    assert [item["criterion_id"] for item in criteria] == ["criterion_1", "criterion_2"]
    assert [item["key"] for item in criteria] == ["sep3", "rrt"]
    assert [
        (item["n_before"], item["n_excluded"], item["n_remaining"]) for item in criteria
    ] == [
        (60, 10, 50),
        (50, "<10", 40),
    ]
    text = methods(synthetic)
    assert text.index("criterion_1") < text.index("criterion_2")
    assert "n_excluded=<10" in text
    flow = tools_results._builder_flow(synthetic)
    assert [(step.step, step.excluded) for step in flow[-2:]] == [
        ("criterion_1", 10),
        ("criterion_2", None),
    ]


def test_reader_binds_newest_build_for_path_and_checks_schema(synthetic):
    first = build(synthetic)
    other = build(synthetic, name="other")
    newer = build(synthetic, end=3)
    assert all(result["status"] == "ok" for result in (first, other, newer))
    path = "tables/trial.parquet"
    read = receipts.read_population_context
    assert read(synthetic, "tables/missing.parquet") is None
    assert (
        read(synthetic, path)["population"]["criteria"][0]["window"]["end_hours"] == 3
    )
    assert (
        read(synthetic, "tables/other.parquet")["population"]["criteria"][0]["window"][
            "end_hours"
        ]
        == 6
    )

    journal = synthetic.workspace / "receipts/analysis_calls.json"
    payload = receipts.read_analysis(synthetic)
    payload["builder_definitions"][-1]["population_context"]["schema_version"] = 2
    journal.write_text(json.dumps(payload))
    assert read(synthetic, path) is None
    legacy = tools_results.render_cohort(payload["builder_definitions"][-1:])
    assert "criteria" in legacy and "tte_anchor@1" not in legacy


def test_default_build_records_admission(synthetic):
    # S2805/LB-16 (rvg4bb2 BLOCKER supersedes g4bb1 legacy layout)
    # S2805/LB-16 (rvg4bb2 BLOCKER supersedes g4bb1 legacy layout)
    result = receipts.dispatch_recorded(
        BUILD, {"name": "legacy", "concepts": [{"key": "age"}]}, synthetic
    )
    assert result["status"] == "ok", result
    record = result["data"]["population_context"]
    assert record["time_zero"]["anchor"] == "icu_admission"
    assert record["time_zero"]["time_zero_hours"] == 0
    receipt = receipts.read_population_context(synthetic, "tables/legacy.parquet")
    assert receipt == record


def test_native_guard_and_shared_rounding(synthetic, monkeypatch):
    from dataclasses import replace

    ctx = replace(synthetic, config=EngineConfig(engine="pi", round_to=8))
    stays = list(range(57))
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *_: (stays, {"source_icu_stays": {"n": len(stays)}}),
    )
    args = {"name": "direct", "concepts": [{"key": "age"}], "landmark_hours": 6}
    result = registry.dispatch(BUILD, args, ctx)
    assert result["status"] == "ok"
    assert (
        result["data"]["n_rows"]
        == result["data"]["population_context"]["cohort_size"]["rounded_n"]
        == 40
    )
    assert (
        guard.guard_output(result, ctx)[0]["data"]["population_context"]
        == result["data"]["population_context"]
    )
    recorded = build(synthetic)
    assert (
        guard.guard_output(recorded, synthetic)[0]["data"]["population_context"]
        == recorded["data"]["population_context"]
    )


@pytest.mark.parametrize(
    ("path", "field", "value"),
    [
        ((), "schema_version", True),
        (("population", "criteria", 0, "window"), "end_hours", 48.0),
        (("population", "criteria", 0), "n_excluded", 3),
        (("population", "criteria", 0), "n_before", 13),
        (("population", "criteria", 0), "n_remaining", "raw_text_leak"),
        (("cohort_size",), "rounded_n", 3),
        (("cohort_size",), "suppressed", True),
        (("dialysis",), "status", "unknown_status"),
        (("dialysis",), "status", "unavailable"),
        (("time_zero",), "anchor", "icu_admission"),
        (("time_zero",), "time_zero_hours", -5.0),
    ],
)
def test_context_rejects_invalid_cells_and_anchors(synthetic, path, field, value):
    from easyicu.pi_engine.builder_context import population_context_from_build

    data = build(synthetic)["data"]
    target = data["population_context"]
    for key in path:
        target = target[key]
    target[field] = value
    assert population_context_from_build(data) is None


def test_landmark_eligibility_caps(synthetic, monkeypatch):
    def unexpected_filter(*_):
        pytest.fail("Time-zero validation must happen before extraction")

    monkeypatch.setattr(tools_data, "_select_stays", unexpected_filter)
    args = {
        "name": "future",
        "concepts": [{"key": "age"}],
        "landmark_hours": 6,
        "population": {"los_max_hours": 48},
    }
    assert registry.dispatch(BUILD, args, synthetic)["status"] == "error"
    assert (
        registry.dispatch(
            BUILD, dict(args, population={}, landmark_hours=73), synthetic
        )["status"]
        == "error"
    )


@pytest.mark.parametrize(
    ("outcome", "hours", "population"),
    [
        ("mort_28d", 28 * 24, {"los_min_hours": 24}),
        ("followup_days_28d", 28 * 24 + 1, {"los_min_hours": 28 * 24 + 2}),
        ("mort_28d", 28 * 24, {"los_max_hours": 24}),
        ("followup_days_28d", 28 * 24, {"los_min_hours": 24, "los_max_hours": 48}),
    ],
)
def test_recorded_landmark_horizon_precedes_stay_bounds(
    synthetic, outcome, hours, population
):
    result = receipts.dispatch_recorded(
        BUILD,
        {
            "name": "expired_horizon",
            "concepts": [{"key": "age"}],
            "outcomes": [outcome],
            "landmark_hours": hours,
            "population": population,
        },
        synthetic,
    )
    assert result["status"] == "error"
    assert result["error_code"] == "pe_landmark_horizon"
    assert result["guard"] == "passed"
    assert not result["files"]
    assert not (synthetic.workspace / "tables/expired_horizon.parquet").exists()


def test_population_coverage_and_methods_provenance(synthetic, monkeypatch):
    def followup(table, *_):
        table["icu_followup_hours"] = 1.0
        return {"icu_followup_hours": "hours"}

    monkeypatch.setattr(tools_data, "_landmark_followup", followup)
    args = {
        "name": "indexed",
        "concepts": [{"key": "age"}],
        "population": {"adult": True, "los_min_hours": 0},
    }
    admission = receipts.dispatch_recorded(BUILD, args, synthetic)["data"][
        "population_context"
    ]
    assert admission["time_zero"]["anchor"] == "icu_admission"
    landmark = receipts.dispatch_recorded(
        BUILD,
        dict(
            args, name="trial", outcomes=["icu_death"], population={}, landmark_hours=6
        ),
        synthetic,
    )
    assert (
        landmark["data"]["population_context"]["variables"]["icu_followup_hours"][
            "role"
        ]
        == "outcome"
    )
    rendered = methods(synthetic)
    assert "tables/indexed.parquet** (build 1" in rendered
    assert "tables/trial.parquet** (build 2" in rendered
    monkeypatch.setattr(
        receipts, "read_analysis", lambda _: {"builder_definitions": None}
    )
    assert receipts.read_population_context(synthetic, "tables/trial.parquet") is None


def test_results_reads_criteria_without_legacy_flow(synthetic, monkeypatch):
    result = build(synthetic)
    path = result["data"]["path"]
    journal = receipts.read_analysis(synthetic)
    row = journal["builder_definitions"][-1]
    row.update(cohort_flow={}, definitions=[])
    monkeypatch.setattr(receipts, "read_analysis", lambda _: journal)
    assert (
        receipts.read_population_context(synthetic, path) == row["population_context"]
    )
    flow = tools_results._builder_flow(synthetic)
    assert [stage.step for stage in flow] == ["criterion_1", "criterion_2"]
    assert all(stage.reason for stage in flow)


def test_open_generation_after_failed_rebuild(synthetic, monkeypatch):
    first = build(synthetic, end=3)
    path = first["data"]["path"]
    assert receipts.read_population_context(synthetic, path) is not None
    atomic_write = receipts.atomic_write

    def fail_journal(dest, *args, **kwargs):
        if dest.name == "analysis_calls.json":
            raise OSError
        atomic_write(dest, *args, **kwargs)

    stays = list(range(57))
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *a: (stays, {"source_icu_stays": {"n": len(stays)}}),
    )
    monkeypatch.setattr(receipts, "atomic_write", fail_journal)
    assert build(synthetic, end=6)["error_code"] == "pe_analysis_receipt_failed"
    assert receipts.read_population_context(synthetic, path) is None


def test_open_count_policy_can_resuppress_a_rounded_value(synthetic, monkeypatch):
    from dataclasses import replace

    ctx = replace(synthetic, config=EngineConfig(engine="pi", min_cell=41, round_to=8))
    stays = list(range(57))
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *a: (stays, {"source_icu_stays": {"n": len(stays)}}),
    )
    args = dict(name="one_round", concepts=[{"key": "age"}], landmark_hours=6)
    result = registry.dispatch(BUILD, args, ctx)
    assert result["status"] == "ok"
    data = result["data"]
    assert (
        data["n_rows"] == data["population_context"]["cohort_size"]["rounded_n"] == 40
    )
    flow = json.loads((ctx.workspace / result["files"][1]).read_text())
    assert flow[-1]["n_remaining"] == data["cohort_flow"]["landmark"]["n"] == 40
    assert guard.guard_output(result, ctx)[0]["data"] == data
    stricter = replace(ctx, config=ctx.config.model_copy(update={"min_cell": 58}))
    projected, _ = guard.guard_output(result, stricter)
    assert projected["data"]["n_rows"] == "<58"
    assert projected["data"]["population_context"]["cohort_size"] == {
        "rounded_n": None,
        "suppressed": True,
    }


@pytest.mark.parametrize("fail_write", [False, True])
def test_superseded_receipt_is_omitted(synthetic, monkeypatch, fail_write):
    from test_c195_definitions import _manuscript

    initial = build(synthetic, end=3)
    path = initial["data"]["path"]
    assert "time zero" in _manuscript(synthetic, monkeypatch).lower()
    args = dict(
        name="trial",
        concepts=[{"key": "age"}],
        landmark_hours=6,
        population={"criteria": [criterion("sep3", "include", 6)]},
    )
    if fail_write:
        write = receipts.atomic_write

        def fail_journal(dest, *args, **kwargs):
            if dest.name == "analysis_calls.json":
                raise OSError
            return write(dest, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(receipts, "atomic_write", fail_journal)
            assert (
                receipts.dispatch_recorded(BUILD, args, synthetic)["status"] == "error"
            )
    else:
        assert registry.dispatch(BUILD, args, synthetic)["status"] == "ok"
    assert receipts.read_population_context(synthetic, path) is None
    request = dict(
        mode="replace", question="Synthetic trial", database="miiv_demo", cohort_flow=[]
    )
    assert registry.dispatch("pe_results_record", request, synthetic)["status"] == "ok"
    assert not tools_results._read_results(synthetic).cohort_flow
    assert "time zero" not in _manuscript(synthetic, monkeypatch).lower()


def test_stricter_guard_suppresses_counts_that_rounded_up(synthetic, monkeypatch):
    from dataclasses import replace

    config = EngineConfig(engine="pi", min_cell=41, round_to=8)
    ctx = replace(synthetic, config=config)
    stays = list(range(65))
    monkeypatch.setattr(
        tools_data,
        "_select_stays",
        lambda *a: (stays, {"source_icu_stays": {"n": len(stays)}}),
    )
    result = registry.dispatch(
        BUILD,
        dict(name="trial", concepts=[{"key": "age"}], landmark_hours=6, population={}),
        ctx,
    )
    assert result["data"]["n_rows"] == 80
    stricter = replace(ctx, config=config.model_copy(update={"min_cell": 79}))
    projected, _ = guard.guard_output(result, stricter)
    assert projected["data"]["n_rows"] == "<79"
    assert projected["data"]["population_context"]["cohort_size"] == {
        "rounded_n": None,
        "suppressed": True,
    }
