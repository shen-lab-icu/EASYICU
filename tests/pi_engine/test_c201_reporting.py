"""Synthetic coverage for ordered cohort flow and run-private aggregates."""

import json
from importlib import import_module
from pathlib import Path
from stat import S_IMODE
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import receipts, sandbox, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace, run_directories

BUILD = "pe_data_build_table"
NAME = "synthetic"
EXPOSURE = "synthetic_signal"
FOLLOWUP = "synthetic_complete"
FILENAME = f"cohort_flow_{NAME}.json"
PUBLIC = f"results/{FILENAME}"
ARGS = {
    "name": NAME,
    "population": {
        "adult": True,
        "icu_stays": "first",
        "exclude_chronic_dialysis": True,
    },
    "landmark_hours": 24,
    "concepts": [{"key": EXPOSURE}, {"key": FOLLOWUP}],
}


@pytest.fixture
def source(tmp_path, monkeypatch):
    stays = pd.RangeIndex(47, name="stay_id")
    demographics = pd.DataFrame(
        {
            "patient_id": stays,
            "age": [15] * 4 + [50] * 43,
            "los_hours": [72] * 4 + [6] * 11 + [72] * 32,
        }
    )
    monkeypatch.setattr(
        tools_data.PatientFilter, "_load_demographics", lambda _: demographics
    )
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="miiv"),
    )
    monkeypatch.setattr(
        tools_data,
        "_profile",
        lambda _: SimpleNamespace(
            schema_database="miiv",
            icu_los=True,
            concept=lambda key: SimpleNamespace(
                defined=True, mapped=key == "esrd_dialysis"
            ),
        ),
    )
    monkeypatch.setattr(
        tools_data,
        "derive_raw_source_first_icu_stay",
        lambda **_: (
            SimpleNamespace(
                frame=pd.DataFrame({"stay_id": stays, "first_icu_stay": stays >= 18})
            ),
            {"order_rule": "earliest_order_time_per_patient"},
        ),
    )

    def load_column(column, _database, _source, id_col, selected):
        index = pd.Index(selected, name=id_col)
        values = {
            "esrd_dialysis": index < 20,
            "los_icu": 3.0,
            EXPOSURE: pd.Series(1.0, index=index).where(index < 27),
            FOLLOWUP: 2.0,
        }
        return pd.DataFrame(
            {column.key: values[column.key]}, index=index
        ).reset_index(), None

    def load_death(_database, _source, *, patient_ids):
        index = pd.Index(patient_ids["stay_id"], name="stay_id")
        frame = pd.DataFrame(
            {
                "icu_death": index < 24,
                "icu_death_time_hours": pd.Series(24.0, index=index).where(index < 24),
            },
            index=index,
        ).reset_index()
        frame.attrs["event_time_kind"] = "recorded"
        return frame

    monkeypatch.setattr(tools_data, "_load_column", load_column)
    monkeypatch.setattr(tools_data.icu_mortality, "load_icu_death", load_death)
    work = tmp_path / "work"
    work.mkdir()
    private_dir = tmp_path / "private"
    private_dir.mkdir(mode=0o700)
    return ToolContext(
        "synthetic",
        "synthetic",
        work,
        {"database": "miiv", "path": str(tmp_path)},
        EngineConfig(engine="pi"),
        work / "guard.jsonl",
        private_dir=private_dir,
    )


def _build(ctx):
    result = dispatch(BUILD, ARGS, ctx)
    assert result["status"] == "ok"
    assert result["guard"] == "passed"
    return result


def test_flow_steps_follow_selection_order(source):
    result = _build(source)
    assert PUBLIC in result["files"], "ordered flow is a returned workspace artifact"
    exported = json.loads((source.workspace / PUBLIC).read_text(encoding="utf-8"))
    exact = receipts.private_flow(source.private_dir, NAME)["cohort_flow"]
    steps = ["source_icu_stays", "age", "first_icu_stay", "landmark", "chronic_dialysis"]
    rules = [
        "All ICU stays in the bound source.",
        "age_min_years",
        "icu_stays",
        "landmark",
        "chronic_dialysis",
    ]
    fields = {"step", "order", "rule", "n_before", "n_excluded", "n_remaining"}
    for rows in (exported, exact):
        assert [row["step"] for row in rows] == steps, (
            "flow records every step in application order"
        )
        assert [row["order"] for row in rows] == list(range(1, len(steps) + 1))
        assert [row["rule"] for row in rows] == rules
        assert all(row.keys() == fields for row in rows)
    reconciled = all(
        row["n_before"] - row["n_excluded"] == row["n_remaining"] for row in exact
    )
    assert reconciled
    continuous = all(
        a["n_remaining"] == b["n_before"] for a, b in zip(exact, exact[1:])
    )
    assert continuous
    assert [row["n_remaining"] for row in exported] == [50, 40, 30, 20, 20]
    assert [row["n_excluded"] for row in exported] == ["<10", "<10", 10, "<10", "<10"]
    assert [row["n_before"] for row in exported] == [50, 50, 40, 30, 20]
    assert list(result["data"]["cohort_flow"]) == steps

    population = dict(ARGS["population"], los_min_hours=12)
    assert dispatch(BUILD, dict(ARGS, population=population), source)["status"] == "ok"
    population = dict(population, los_min_hours=ARGS["landmark_hours"] + 1)
    assert dispatch(BUILD, dict(ARGS, population=population), source)["status"] == "error"
    population = dict(population, los_min_hours=0)
    legacy = dispatch(BUILD, dict(ARGS, name="legacy", population=population, landmark_hours=None), source)
    assert [row["n_remaining"] for row in receipts.private_flow(source.private_dir, "legacy")["cohort_flow"]] == [47, 43, 43, 29, 27]
    assert legacy["data"]["cohort_flow"]["los"]["n"] == 40
    long_name = "a_" * 24
    longest = dispatch(BUILD, {**ARGS, "name": long_name}, source)
    assert longest["guard"] == "passed"
    assert f"results/cohort_flow_{long_name}.json" in longest["files"]
    oversized = dispatch(BUILD, {**ARGS, "name": long_name + "a"}, source)
    assert oversized["error_code"] == "pe_invalid_arguments"
    assert oversized["files"] == []


def test_private_file_is_owner_only_and_run_scoped(source, tmp_path):
    study = EngineWorkspace(tmp_path, "synthetic", "synthetic")
    first = study.create_run("synthetic", "first", source.source, source.config)
    second = study.create_run("synthetic", "second", source.source, source.config)
    for ctx in (first, second):
        result = _build(ctx)
        private = ctx.private_dir / FILENAME
        assert private.is_file(), "receipt is written to the run's private directory"
        assert S_IMODE(private.parent.stat().st_mode) == 0o700
        assert S_IMODE(private.stat().st_mode) == 0o600
        assert not (ctx.workspace / "private").exists()
        different = (
            receipts.private_flow(ctx.private_dir, NAME)["n_rows"]
            != result["data"]["n_rows"]
        )
        assert different
    assert first.private_dir != second.private_dir
    legacy = first.workspace.parent / "legacy"
    legacy.mkdir()
    assert set(run_directories(tmp_path)) == {first.workspace, second.workspace, legacy}


def test_private_aggregates_stay_out_of_outputs(source, monkeypatch):
    # Check the builder's projection before dispatch, since dispatch also suppresses small cells.
    raw = tools_data._build_table(
        tools_data.BuildTableParams.model_validate(ARGS), source
    )
    safe = raw.data["columns"][EXPOSURE]["non_missing"] == "<10"
    assert safe, "the builder suppresses small non-missing counts before dispatch"
    assert raw.data["cohort_flow"]["age"]["excluded"] == "<10"
    result = _build(source)
    assert result["data"]["columns"][EXPOSURE]["non_missing"] == "<10"
    assert result["data"]["cohort_flow"]["age"]["excluded"] == "<10"
    run = receipts.RunReceipt(source, {}, {BUILD})
    run.record_tool(BUILD, result)
    reported = receipts.read_receipt(source.workspace)["deliverables"]
    assert [item["path"] for item in reported] == [PUBLIC]
    assert all("private" not in Path(path).parts for path in result["files"])

    private = source.private_dir / FILENAME
    assert private.is_file()

    def capture(argv):
        inputs = [
            Path(argv[i + 1])
            for i, arg in enumerate(argv)
            if arg in {"--bind", "--ro-bind"}
        ]
        assert not any(private.is_relative_to(path) for path in inputs)
        assert not any(path.name == "private" for path in inputs)
        return 0, b"", b""

    monkeypatch.setattr(sandbox, "_capture", capture)
    assert dispatch("pe_sandbox_run_python", {"code": "pass"}, source)["status"] == "ok"

    tool_dir = Path(__file__).resolve().parents[2] / "tools/pi_engine"
    monkeypatch.syspath_prepend(str(tool_dir))
    bridge = import_module("deliverables_bridge")
    from test_b3_analysis_two_sections import certify_export

    certify_export(source.workspace)
    # The sandbox script above gives the bridge a real workspace artifact to collect.
    bridge.bridge_deliverables(source.workspace.parent, {}, {})
    delivered = source.workspace / "deliverables"
    assert (delivered / "analysis.py").is_file()
    private_bytes = private.read_bytes()
    for item in delivered.rglob("*"):
        assert "private" not in item.relative_to(delivered).parts
        leaked = item.is_file() and item.read_bytes() == private_bytes
        assert not leaked


def test_private_aggregates_keep_exact_counts(source):
    result = _build(source)
    private = source.private_dir / FILENAME
    assert private.is_file(), "build persisted exact aggregate receipt"
    exact = receipts.private_flow(source.private_dir, NAME)
    assert exact.keys() == {"cohort_flow", "n_rows", "non_missing"}
    correct_rows = exact["n_rows"] == 23 and exact["n_rows"] != result["data"]["n_rows"]
    assert correct_rows, "private table row count remains exact"
    correct_columns = exact["non_missing"] == {EXPOSURE: 3, FOLLOWUP: 23}
    assert correct_columns, "private per-column counts remain exact"
    correct_flow = [row["n_remaining"] for row in exact["cohort_flow"]] == [47, 43, 29, 23, 23]
    assert correct_flow, "private attrition counts remain exact"
