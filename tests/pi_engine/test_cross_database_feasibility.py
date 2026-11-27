import pyarrow as pa
import pyarrow.parquet as pq

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch


def probe(root, keys, db="miiv", table="synthetic"):
    source, config = {"database": db}, EngineConfig(engine="pi")
    ctx = ToolContext("s", "r", root, source, config, root / "guard.jsonl")
    args = dict(strategy="availability", concepts=keys, table=table)
    return dispatch(
        "pe_data_sources", dict(args, databases=["eicu", "miiv", "sicdb"]), ctx
    )


def test_matrix_and_structurally_blocked_probe(tmp_path):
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

    build = dict(name="synthetic", outcomes=["crea"])
    journal = {"tables": {"tables/synthetic.parquet": build}}
    reader = "easyicu.pi_engine.tools_data.read_analysis"
    monkeypatch.setattr(reader, lambda _: journal)
    assert probe(tmp_path, ["crea", "lact", "mech_vent"])["status"] == "error"


def test_registered_outcome_probe_is_refused(tmp_path):
    result = probe(tmp_path, ["hospital_mortality"])
    assert result["status"] == "error"
    assert result["summary"] == "Feasibility requires non-outcome concepts."
