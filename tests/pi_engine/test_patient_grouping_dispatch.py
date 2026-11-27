from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import receipts, tools_data
from easyicu.pi_engine.registry import dispatch
from tests.pi_engine.test_pm1a_data import context as builder_context

STAY, PID = "patientunitstayid", "uniquepid"


@pytest.fixture
def build(builder_context, monkeypatch):  # noqa: F811
    def age(column, database, source, id_col, stays):
        return pd.DataFrame({id_col: stays, column.key: 42.0}), None

    patch = monkeypatch.setattr
    patch(tools_data, "_load_column", age)
    patch(tools_data, "_select_stays", lambda *_: ([1, 2, 3], {}))
    ctx = replace(builder_context, private_dir=builder_context.workspace)
    ctx.source["path"] = str(ctx.workspace)
    demo = SimpleNamespace()
    patch(tools_data, "verified_public_demo_raw", lambda _: demo)

    def run(db="eicu", **args):
        ctx.source["database"] = demo.database = db
        args.update(name="cohort", concepts=[{"key": "age"}])
        return dispatch("pe_data_build_table", args, ctx)

    return run


@pytest.mark.parametrize("case", [None, "dup", "frac", "na", "blank", "gap", STAY, PID])
def test_patient_grouping(build, tmp_path, case):
    raw = ["synthetic-z", "synthetic-a", "synthetic-z", "synthetic-b"]
    stays = {"dup": [1, 1, 3, 4], "frac": [1.5, 2, 3, 4], "gap": [1, 2, 5, 4]}
    patients = {"na": ["a", None, "c", "d"], "blank": ["a", " ", "c", "d"]}
    frame = pd.DataFrame({STAY: stays.get(case, [1, 2, 3, 4])})
    frame[PID] = patients.get(case, raw)
    frame = frame.drop(columns=[case] if case in frame else [])
    frame.to_parquet(tmp_path / "patient.parquet")
    result = build(include_patient_key=True)
    if case:
        assert result.get("error_code") == "pe_table_failed" and result["files"] == []
        return
    data = result["data"]
    table = pd.read_parquet(tmp_path / data["path"], columns=["patient_key"])
    assert table.patient_key.equals(pd.Series([3, 1, 3], dtype="int64"))
    exact = receipts.private_flow(tmp_path, "cohort")
    assert data["n_patients"] == "<10" and data["patient_identity_available"] is True
    assert exact["n_patients"] == 2 and exact["patient_grouping"]["patients"] == 3
    assert all(value not in str((result, exact)) for value in raw)
    assert "patient_key" not in data["columns"]


@pytest.mark.parametrize("database,unit", [("eicu", "icu_stay"), ("hirid", "row")])
def test_unavailable_identity(build, database, unit):
    result = build(db=database)
    assert result["status"] == "ok"
    data = result["data"]
    assert data["analysis_unit"] == unit and data["patient_identity_available"] is False
    assert data["n_patients"] == "unavailable (no patient identifier)"
