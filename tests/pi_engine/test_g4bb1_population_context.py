import json
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import receipts, tools_data, tools_results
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
        "binding_policy": "first_time_all_criteria_hold",
    }
    assert record["variables"]["age"] == {"dtype": "bool", "role": "concept"}
    assert set(record["definitions"]) == {"tte_eligibility_order@1", "tte_time_zero@1"}
    text = methods(synthetic)
    assert "tte_time_zero@1" in text and "Hernán" in text
    assert "strategy assignment" in text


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
    assert "criteria" in legacy and "tte_time_zero@1" not in legacy


def test_default_build_keeps_legacy_layout(synthetic):
    result = receipts.dispatch_recorded(
        BUILD, {"name": "legacy", "concepts": [{"key": "age"}]}, synthetic
    )
    assert result["status"] == "ok", result
    assert "population_context" not in result["data"]
    assert "population_context" not in receipts.read_builder_definitions(synthetic)[0]
