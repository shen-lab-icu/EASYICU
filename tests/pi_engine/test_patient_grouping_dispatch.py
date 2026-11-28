from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import receipts, tools_data
from easyicu.pi_engine.registry import dispatch
from easyicu.webserver import raw_source_authority as authority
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

    def run(db="eicu", *, recorded=False, **args):
        ctx.source["database"] = demo.database = db
        args.setdefault("name", "cohort")
        args.setdefault("concepts", [{"key": "age"}])
        call = receipts.dispatch_recorded if recorded else dispatch
        return call("pe_data_build_table", args, ctx)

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
        plain = build()
        assert plain["status"] == "ok"
        assert plain["data"]["patient_identity_available"] is False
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


@pytest.mark.parametrize(
    "case",
    "float small empty gap absent corrupt bool datetime nested row".split(),
)
def test_builder_identity_receipts(build, builder_context, monkeypatch, tmp_path, case):  # noqa: F811
    stays = [] if case == "empty" else list(range(26))
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    group_size = 9 if case == "small" else 12
    frame = pd.DataFrame(
        {STAY: range(46), PID: [i % group_size if i < 26 else i for i in range(46)]}
    )
    if case == "float":
        frame[STAY] = frame[STAY].astype(float)
    elif case == "gap":
        frame.loc[0, STAY] = 90
    elif case in {"bool", "datetime"}:
        frame[STAY] = True if case == "bool" else pd.to_datetime(frame[STAY])
    elif case == "nested":
        frame[STAY] = [[value, value] for value in frame[STAY]]
    path = tmp_path / "patient.parquet"
    if case == "corrupt":
        path.write_bytes(b"PAR1")
    elif case not in {"absent", "row"}:
        frame.to_parquet(path)
    result = build(db="hirid" if case == "row" else "eicu", recorded=True)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    data = result["data"]
    counts = {"float": 10, "small": "<10", "empty": "<10"}
    assert data["n_patients"] == counts.get(case, "unavailable (no patient identifier)")
    assert data["patient_identity_available"] is (case in counts)
    assert data["analysis_unit"] == ("row" if case == "row" else "icu_stay")
    writer = receipts.RunReceipt(builder_context, {}, {"pe_data_build_table"})
    writer.record_tool("pe_data_build_table", result)
    journal = receipts.read_analysis(builder_context)["builder_definitions"][0]
    run = receipts.read_receipt(tmp_path)["tools_called"][0]
    fields = "path n_patients patient_identity_available analysis_unit n_rows".split()
    for field in fields:
        assert journal[field] == run[field] == data[field]
    if case == "gap":
        assert build(name="independent", concepts=[{"key": "weight"}])["status"] == "ok"


@pytest.mark.parametrize("database", ["hirid", "nwicu"])
def test_explicit_grouping_requires_verified_identity(build, database):
    result = build(db=database, include_patient_key=True)
    assert result.get("error_code") == "pe_table_failed" and result["files"] == []
    assert result["data"]["error_class"] == "RawSourceAuthorityError"


@pytest.mark.parametrize("rows", [0, 9, 12])
def test_patient_suppression_preserves_advisories(build, tmp_path, monkeypatch, rows):
    raw = {STAY: range(12), PID: [f"synthetic-{i % 5}" for i in range(12)]}
    pd.DataFrame(raw).to_parquet(tmp_path / "patient.parquet")
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (list(range(rows)), {}))

    def age(column, database, source, id_col, stays):
        values = [42.0 if i < 2 else None for i in stays]
        return pd.DataFrame({id_col: stays, column.key: values}), None

    monkeypatch.setattr(tools_data, "_load_column", age)
    plain, grouped = build(), build(include_patient_key=True)
    assert grouped["status"] == "ok" and grouped["data"]["n_patients"] == "<10"
    assert grouped["data"]["n_rows"] == (10 if rows == 12 else "<10")
    assert (grouped["guard"], grouped["summary"]) == ("passed", plain["summary"])
    expected = ("high_missingness",) if rows == 12 else ()
    assert tuple(grouped["data"].get("advisories", {})) == expected


def test_grouping_rejects_invalid_raw_root(tmp_path, monkeypatch):
    raw = {STAY: [1, 2], PID: ["synthetic-a"] * 2}
    pd.DataFrame(raw).to_parquet(tmp_path / "patient.parquet")
    link = tmp_path / "linked"
    link.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    for root in (link, ".", None):
        with pytest.raises(authority.RawSourceAuthorityError, match="non-symlink"):
            authority.group_raw_stays(root, "eicu")
    assert "group_raw_stays" in authority.__all__
