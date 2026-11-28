import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import record_analysis
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.tools_data import ABSENCE_SEMANTICS_METADATA as METADATA_KEY


def probe(root, keys, db="miiv", table="synthetic", dbs=("eicu", "miiv", "sicdb")):
    source, config = {"database": db} if db else {}, EngineConfig(engine="pi")
    ctx = ToolContext("s", "r", root, source, config, root / "guard.jsonl")
    args = dict(strategy="availability", concepts=keys, table=table)
    return dispatch("pe_data_sources", dict(args, databases=list(dbs)), ctx)


def test_matrix_and_structurally_blocked_probe(tmp_path):
    path = tmp_path / "tables" / "synthetic.parquet"
    path.parent.mkdir()
    pq.write_table(pa.table({"crea": []}), path)
    result = probe(tmp_path, ["susp_inf"], db="sic")
    assert result["status"] == "ok"
    data = result["data"]
    expected = dict(eicu="full", miiv="degraded", sic="blocked")
    assert data["cross_database_feasibility"] == expected
    cells = data["availability"]["susp_inf"]
    assert {db: cell["status"] for db, cell in cells.items()} == expected
    assert "samp" in cells["sic"]["missing_dependencies"]
    assert cells["sic"]["source_missing_tables"] == []
    row = data["real_data_feasibility"]["sic"]["susp_inf"]
    assert row["missingness_applicable"] is False


def test_projected_presence_and_event_semantics(tmp_path, monkeypatch):
    path = tmp_path / "tables" / "synthetic.parquet"
    path.parent.mkdir()
    frame = dict(crea=[1.0] * 30 + [None] * 10, lact=[None] * 10 + [2.0] * 30)
    frame.update(mech_vent=[True] * 10 + [None] * 30, death=pa.nulls(40))
    pq.write_table(pa.table(frame), path)
    read = pq.ParquetFile.read

    def projected(self, *, columns):
        assert set(columns) == {"crea", "lact", "mech_vent"}
        return read(self, columns=columns)

    monkeypatch.setattr(pq.ParquetFile, "read", projected)
    result = probe(tmp_path, ["creatinine", "lact", "mech_vent"])
    assert result["status"] == "ok"
    rows = result["data"]["real_data_feasibility"]["miiv"]
    expected = dict(denominator_n=40, n_present=30, n_joint_complete=20)
    assert rows["crea"] == dict(presence=expected, missingness_applicable=True)
    assert rows["mech_vent"]["missingness_applicable"] is False
    assert rows["mech_vent"]["presence"]["n_present"] == 40

    cfg = EngineConfig(engine="pi")
    ctx = ToolContext("s", "r", tmp_path, {}, cfg, tmp_path / "guard.jsonl")
    ignored = dispatch("pe_data_sources", {"table": "synthetic"}, ctx)
    assert ignored["status"] == "error" and not ignored.get("error_code")
    saved = dict(status="ok", guard="passed", files=["tables/synthetic.parquet"])
    for outcome in ("crea", "aki", "kdigo_aki", "aki_stage", "kdigo_stage"):
        build = dict(name="synthetic", outcomes=[outcome])
        record_analysis(ctx, "pe_data_build_table", build, saved)
        keys = ["crea", "lact", "mech_vent"] if outcome == "crea" else ["aki"]
        result = probe(tmp_path, keys)
        assert result["status"] == "error"
        assert result["summary"] == "Feasibility requires non-outcome concepts."


def test_registered_outcome_probe_is_refused(tmp_path):
    result = probe(tmp_path, ["hospital_mortality"])
    assert result["status"] == "error"
    assert result["summary"] == "Feasibility requires non-outcome concepts."


def test_parquet_absence_and_alias(tmp_path):
    path = tmp_path / "tables" / "synthetic.parquet"
    path.parent.mkdir()
    tags = {"vaso_ind": "positive_only_event", "vaso_ind\0": "as_recorded"}
    frame = dict(crea=[1.0] * 30 + [None] * 10, vaso_ind=[True] * 10 + [None] * 30)
    pq.write_table(pa.table(frame, metadata={METADATA_KEY: json.dumps(tags)}), path)
    rows = probe(tmp_path, ["crea", "vaso_ind"])["data"]["real_data_feasibility"]
    row = rows["miiv"]["vaso_ind"]
    assert row == dict(
        presence=dict(denominator_n=40, n_present=40, n_joint_complete=30),
        missingness_applicable=False,
    )
    tags = {METADATA_KEY: '{"kdigo_aki":"missing_is_unknown"}'}
    for col, n in (("kdigo_aki", 10), ("aki", 20)):
        table = pa.table({col: [True] * n + [None] * (40 - n)}, metadata=tags)
        pq.write_table(table, path)
        rows = probe(tmp_path, ["aki"])["data"]["real_data_feasibility"]
        row = rows["miiv"]["kdigo_aki"]
        assert row["presence"]["n_present"] == n and row["missingness_applicable"]
    path.rename(path.with_name("t1.parquet"))
    data = probe(tmp_path, ["crea"], table=None, dbs=[" miiv_demo "])["data"]
    assert data["cross_database_feasibility"] == {"miiv_demo": "full"}
    for db, table in (("miiv", "missing_tbl"), (None, "t1")):
        result = probe(tmp_path, ["crea"], db=db, table=table)
        assert result["status"] == "error" and not result.get("error_code")


def context(root, db):
    source = {"database": db} if db else {}
    return ToolContext(
        "s", "r", root, source, EngineConfig(engine="pi"), root / "guard.jsonl"
    )


def write_table(root, frame, metadata=None):
    path = root / "tables" / "synthetic.parquet"
    path.parent.mkdir(exist_ok=True)
    pq.write_table(pa.table(frame).replace_schema_metadata(metadata), path)


def test_structurally_blocked_probe_without_table_file(tmp_path):
    result = probe(tmp_path, ["susp_inf"], db="sic")
    assert result["status"] == "ok"
    data = result["data"]
    expected = dict(eicu="full", miiv="degraded", sic="blocked")
    assert data["cross_database_feasibility"] == expected
    cells = data["availability"]["susp_inf"]
    assert {db: cell["status"] for db, cell in cells.items()} == expected
    assert "samp" in cells["sic"]["missing_dependencies"]
    assert cells["sic"]["source_missing_tables"] == []
    row = data["real_data_feasibility"]["sic"]["susp_inf"]
    assert row["missingness_applicable"] is False


def test_projected_presence_with_declared_outcome_from_journal(tmp_path, monkeypatch):
    path = tmp_path / "tables" / "synthetic.parquet"
    path.parent.mkdir()
    frame = dict(crea=[1.0] * 30 + [None] * 10, lact=[None] * 10 + [2.0] * 30)
    frame.update(mech_vent=[True] * 10 + [None] * 30, death=pa.nulls(40))
    pq.write_table(pa.table(frame), path)
    read = pq.ParquetFile.read

    def projected(self, *, columns):
        assert set(columns) == {"crea", "lact", "mech_vent"}
        return read(self, columns=columns)

    monkeypatch.setattr(pq.ParquetFile, "read", projected)
    result = probe(tmp_path, ["creatinine", "lact", "mech_vent"])
    assert result["status"] == "ok"
    rows = result["data"]["real_data_feasibility"]["miiv"]
    expected = dict(denominator_n=40, n_present=30, n_joint_complete=20)
    assert rows["crea"] == dict(presence=expected, missingness_applicable=True)
    assert rows["mech_vent"]["missingness_applicable"] is False
    assert rows["mech_vent"]["presence"]["n_present"] == 40

    build = dict(name="synthetic", outcomes=["crea"])
    journal = {"tables": {"tables/synthetic.parquet": build}}
    reader = "easyicu.pi_engine.tools_data.read_analysis"
    monkeypatch.setattr(reader, lambda _: journal)
    refusal = probe(tmp_path, ["crea", "lact", "mech_vent"])
    assert refusal["status"] == "error"
    assert refusal["summary"] == "Feasibility requires non-outcome concepts."


@pytest.mark.parametrize(
    "key,semantics,mode,expected",
    [
        ("vaso_ind", "positive_only_event", "as_recorded", (40, 30, False)),
        ("kdigo_aki", "missing_is_unknown", None, (10, 10, True)),
        ("vaso_ind", "positive_only_event", "assessable_negative", (10, 10, True)),
    ],
)
def test_builder_absence_tags(tmp_path, key, semantics, mode, expected):
    tags = {key: semantics}
    if mode:
        tags[key + "\0"] = mode
    write_table(
        tmp_path,
        {"crea": [1.0] * 30 + [None] * 10, key: [True] * 10 + [None] * 30},
        {b"easyicu.pi_engine.absence_semantics": json.dumps(tags).encode()},
    )
    result = probe(tmp_path, ["crea", key])
    assert result["status"] == "ok"
    cell = result["data"]["real_data_feasibility"]["miiv"][key]
    presence = cell["presence"]
    present, joint, applicable = expected
    assert presence["n_present"] == present
    assert presence["n_joint_complete"] == joint
    assert cell["missingness_applicable"] is applicable


@pytest.mark.parametrize("outcome", ["aki", "kdigo_aki", "aki_stage", "kdigo_stage"])
def test_declared_outcome_alias_refused(tmp_path, monkeypatch, outcome):
    write_table(tmp_path, {"kdigo_aki": [True] * 20 + [None] * 20})
    record_analysis(
        context(tmp_path, "miiv"),
        "pe_data_build_table",
        dict(name="synthetic", outcomes=[outcome]),
        dict(status="ok", guard="passed", files=["tables/synthetic.parquet"]),
    )
    monkeypatch.setattr(pq, "ParquetFile", lambda *_: pytest.fail("Outcome read"))
    result = probe(tmp_path, ["aki"])
    assert result["status"] == "error"
    assert result["summary"] == "Feasibility requires non-outcome concepts."


def test_demo_inherits_schema(tmp_path):
    result = probe(tmp_path, ["crea"], table=None, dbs=("miiv_demo",))
    assert result["data"]["cross_database_feasibility"] == {"miiv_demo": "full"}


@pytest.mark.parametrize(
    "db,table,need",
    [
        ("miiv", "missing_tbl", "readable table"),
        (None, "synthetic", "bound data source"),
    ],
)
def test_table_probe_requires_binding_and_file(tmp_path, db, table, need):
    result = probe(tmp_path, ["crea"], db=db, table=table)
    assert result["status"] == "error"
    assert result["summary"] == f"Feasibility requires a {need}."


def test_projected_registered_alias(tmp_path):
    write_table(tmp_path, {"aki": [True] * 20 + [None] * 20})
    result = probe(tmp_path, ["aki"])
    assert result["status"] == "ok"
    presence = result["data"]["real_data_feasibility"]["miiv"]["kdigo_aki"]["presence"]
    assert presence["n_present"] == 40
