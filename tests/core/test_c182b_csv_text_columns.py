"""Synthetic coverage for the configured text contract at CSV parser boundaries."""

import multiprocessing
import os
from types import SimpleNamespace

import duckdb
import pandas as pd
import pyarrow.csv as arrow_csv
import pytest

from easyicu.api.concepts import _build_fast_scan_expr, load_concepts
from easyicu.config import DataSourceConfig, load_src_cfg
from easyicu.datasource import FilterOp, FilterSpec, ICUDataSource
from easyicu.io.data_converter import DataConverter
from easyicu.runtime.memory_manager import subprocess_batch_load


def _source(root):
    (root / "tokens.csv").write_text(
        "Entry,Numeric_Key,Token,Event_Code,Decimal_Token\n"
        "001,7,0389,0010,38.9\n"
        "002,8,389,0011,38.90\n",
        encoding="utf-8",
    )
    config = DataSourceConfig(
        name="synthetic",
        tables={"tokens": {
            "files": ["tokens.csv"],
            "defaults": {"id_var": "entry", "val_var": "event_code"},
            "cols": {
                "0": {"name": "numeric_key", "spec": "col_integer"},
                "1": {"name": "token", "spec": "col_character"},
                "2": {"name": "decimal_token", "type": "string"},
            },
        }},
    )
    return ICUDataSource(config, base_path=root, format_priority=["csv"])


@pytest.mark.parametrize("parser", ["pandas", "duckdb"])
def test_declared_text_and_identifier_keep_spelling(tmp_path, parser):
    source = _source(tmp_path)
    if parser == "pandas":
        frame = source.load_table("tokens").data
    else:
        scan = _build_fast_scan_expr(SimpleNamespace(datasource=source), "tokens")
        with duckdb.connect() as connection:
            frame = connection.execute(f"SELECT * FROM {scan} ORDER BY Entry").df()
    assert frame["Decimal_Token"].tolist() == ["38.9", "38.90"]
    assert frame["Token"].tolist() == ["0389", "389"]
    assert frame["Entry"].tolist() == ["001", "002"]
    assert frame["Event_Code"].tolist() == ["0010", "0011"]
    assert pd.api.types.is_integer_dtype(frame["Numeric_Key"])


def test_decimal_codes_remain_distinct_in_csv(tmp_path):
    path = tmp_path / "diagnoses_icd.csv"
    path.write_text(
        "hadm_id,icd_code,icd_version\n1,038.9,9\n2,0389,9\n3,38.90,9\n",
        encoding="utf-8",
    )
    source = ICUDataSource(load_src_cfg("miiv"), base_path=tmp_path)
    frame = source.load_table("diagnoses_icd", columns=["icd_code"]).data
    assert frame["icd_code"].tolist() == ["038.9", "0389", "38.90"]


@pytest.mark.parametrize("parser", ["pandas", "arrow"])
def test_numeric_codes_survive_parquet_conversion(tmp_path, monkeypatch, parser):
    monkeypatch.setenv("EASYICU_CSV_READER", parser)
    path = tmp_path / "diagnosis.csv"
    path.write_text(
        "patientunitstayid,icd9code\n1,0389\n2,389\n3,038.9\n4,38.90\n",
        encoding="utf-8",
    )
    converter = DataConverter(tmp_path, database="eicu", chunk_size=2, verbose=False)
    monkeypatch.setattr(converter, "SHARD_THRESHOLD_MB", 0)
    if parser == "arrow":
        monkeypatch.setattr(
            converter, "_convert_with_row_partitioning_pandas",
            lambda *args: pytest.fail("Arrow conversion fell back to pandas"),
        )
    result = converter._convert_file(path)
    assert result["status"] == "completed"
    frame = pd.read_parquet(tmp_path / "diagnosis" / "1.parquet")
    assert frame["icd9code"].tolist() == ["0389", "389", "038.9", "38.90"]
    assert pd.api.types.is_integer_dtype(frame["patientunitstayid"])


@pytest.mark.parametrize("parser", ["pandas", "pyarrow"])
def test_late_alphanumeric_codes_do_not_retype_early_chunks(tmp_path, monkeypatch, parser):
    monkeypatch.setenv("EASYICU_CSV_READER", parser)
    if parser == "pyarrow":
        read_options = arrow_csv.ReadOptions
        monkeypatch.setattr(arrow_csv, "ReadOptions", lambda **kwargs: read_options(block_size=48))
    path = tmp_path / "diagnosis.csv"
    path.write_text(
        "patientunitstayid,icd9code\n1,0389\n2,389\n3,038.9\n4,38.90\n5,A123\n",
        encoding="utf-8",
    )
    converter = DataConverter(tmp_path, database="eicu", chunk_size=2, verbose=False)
    shards = tmp_path / "shards"
    shards.mkdir()
    converter._convert_with_row_partitioning_pandas(path, shards, {"file": path.name})
    frame = pd.read_parquet(shards / "1.parquet")
    assert frame["icd9code"].tolist() == ["0389", "389", "038.9", "38.90", "A123"]


def _write_eicu(root, codes):
    (root / "patient.csv").write_text(
        "patientunitstayid,patienthealthsystemstayid\n1,10\n2,20\n3,30\n",
        encoding="utf-8",
    )
    (root / "diagnosis.csv").write_text(
        "patientunitstayid,icd9code\n" + "".join(
            f"{index},{code}\n" for index, code in enumerate(codes, 1)
        ),
        encoding="utf-8",
    )


def test_numeric_eicu_csv_comorbidity_scores(tmp_path):
    _write_eicu(tmp_path, ["042", "42", "5856"])
    frame = load_concepts(
        ["charlson", "elixhauser"], database="eicu", data_path=tmp_path,
        patient_ids=[1, 2, 3], r_compatible=False, concept_workers=1, parallel_workers=1,
    ).sort_values("patientunitstayid")
    assert frame["charlson"].tolist() == [6, 0, 2]
    assert frame["elixhauser"].tolist() == [0, 0, 5]


def _nested_load(root):
    frame = subprocess_batch_load(
        ["charlson"], "eicu", {"patientunitstayid": [1, 2]}, 1,
        data_path=str(root), r_compatible=False, concept_workers=1, parallel_workers=1,
    )
    frame.to_parquet(root / "scores.parquet", index=False)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="exercises the nested fork worker")
def test_nested_worker_keeps_leading_zero(tmp_path):
    _write_eicu(tmp_path, ["042", "42"])
    worker = multiprocessing.get_context("fork").Process(
        target=_nested_load, args=(tmp_path,), daemon=True,
    )
    worker.start()
    worker.join()
    assert worker.exitcode == 0
    frame = pd.read_parquet(tmp_path / "scores.parquet").sort_values("patientunitstayid")
    assert frame["charlson"].tolist() == [6, 0]


def test_miiv_esrd_membership_uses_exact_source_codes(tmp_path):
    (tmp_path / "icustays.csv").write_text(
        "stay_id,subject_id,hadm_id\n1,10,100\n2,20,200\n3,30,300\n", encoding="utf-8",
    )
    (tmp_path / "admissions.csv").write_text(
        "hadm_id,subject_id,admittime\n100,10,2100-01-01\n"
        "200,20,2100-01-01\n300,30,2100-01-01\n", encoding="utf-8",
    )
    (tmp_path / "diagnoses_icd.csv").write_text(
        "hadm_id,icd_code,icd_version\n100,585.6,9\n200,585.60,9\n300,585.6,10\n",
        encoding="utf-8",
    )
    frame = load_concepts(
        ["esrd_dialysis"], database="miiv", data_path=tmp_path,
        patient_ids=[1, 2, 3], r_compatible=False, concept_workers=1, parallel_workers=1,
    ).sort_values("stay_id")
    assert frame["esrd_dialysis"].tolist() == [True, False, False]


def test_alphanumeric_projection_keeps_identical_bytes(tmp_path):
    source = _source(tmp_path)
    (tmp_path / "tokens.csv").write_text(
        "Entry,Numeric_Key,Token,Event_Code\n001,007,A123,0010\n002,008,B456,0011\n",
        encoding="utf-8",
    )
    frame = source.load_table("tokens").data
    assert frame[["Numeric_Key", "Token"]].to_csv(index=False).encode() == (
        b"Numeric_Key,Token\n7,A123\n8,B456\n"
    )
    selected = source.load_table(
        "tokens", filters=[FilterSpec("Token", FilterOp.IN, ["B456"])],
    ).data
    assert selected["Entry"].tolist() == ["002"]
