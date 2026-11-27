import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch

CONSTRUCTIBLE = "constructible_from_export"


@pytest.mark.parametrize(
    "term, columns, verdict, state",
    [
        ("rass", ["rass"], "ready", "present_in_export"),
        ("fluid balance", ["fluid_balance_cumulative"], "ready", "present_in_export"),
        ("液体平衡", ["urine", "total_input_ml"], "needs_review", CONSTRUCTIBLE),
        ("停镇静药", ["propofol_rate"], "needs_review", CONSTRUCTIBLE),
        ("停镇静药", ["propofol"], "needs_review", "proxy_only"),
        ("rass", [], "needs_review", "reextractable"),
        ("rass", None, "needs_review", "database_capability_only"),
        ("停镇静药", [], "blocked", "not_in_database"),
        ("unregistered intuition", [], "blocked", "not_in_database"),
    ],
)
def test_construct_answerability(tmp_path, monkeypatch, term, columns, verdict, state):
    ctx = ToolContext(
        "test",
        "test",
        tmp_path,
        {"database": "miiv" if columns is None else "unmapped"},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    args = {"query": term, "strategy": "construct_answerability"}
    if columns is not None:
        table = "synthetic" if columns else "empty_concepts"
        args |= {"table_path": f"tables/{table}.parquet", "database": "miiv_demo"}
        path = tmp_path / args["table_path"]
        path.parent.mkdir()
        pq.write_table(
            pa.table({key: pa.array([], type=pa.int8()) for key in columns}), path
        )

    def no_rows(*args, **kwargs):
        pytest.fail("construct feasibility attempted to read rows")

    monkeypatch.setattr(pq, "read_table", no_rows)
    row_methods = "read read_row_group read_row_groups iter_batches scan_contents"
    for method in row_methods.split():
        monkeypatch.setattr(pq.ParquetFile, method, no_rows)

    result = dispatch("pe_concepts_search", args, ctx)
    assert (result["status"], result["guard"], result["files"]) == ("ok", "passed", [])
    data = result["data"]
    assert (data["verdict"], data["source_state"]) == (verdict, state)
    assert data["materialized"] is (verdict == "ready")
    if term != "unregistered intuition":
        assert "miiv" in data["supported_databases"]
    if state == CONSTRUCTIBLE:
        assert set(data["required_primitives"]) == set(columns)
        assert set(data["available_primitives"]) == set(columns)
    if state == "proxy_only":
        assert data["resolution_kind"] == "proxy_only"
        assert data["available_primitives"] == columns
        assert data["missing_primitives"] == ["propofol_rate"]


def test_demo_labels_and_ignored_parameters(tmp_path):
    cfg = EngineConfig(engine="pi")
    source = {"database": "miiv_demo"}
    ctx = ToolContext("s", "r", tmp_path, source, cfg, tmp_path / "guard.jsonl")
    args = dict(query="rass", strategy="construct_answerability")
    for explicit in ({}, {"database": "  miiv_demo  "}):
        result = dispatch("pe_concepts_search", args | explicit, ctx)
        assert result["data"]["source_state"] == "database_capability_only"
    fluid = dict(args, query="fluid balance")
    for db in ("eicu_demo", "mimic_demo", "miiv_demo", "sic_demo"):
        result = dispatch("pe_concepts_search", dict(fluid, database=db), ctx)
        assert result["data"]["verdict"] == "needs_review"
    search = dict(args, strategy="search", database="eicu")
    search["table_path"] = "tables/nonexistent.parquet"
    for invalid in (dict(args, database="   "), dict(args, limit=10), search):
        result = dispatch("pe_concepts_search", invalid, ctx)
        assert result["status"] == "error" and not result.get("error_code")
