import json

import pyarrow as pa
import pyarrow.parquet as pq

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
