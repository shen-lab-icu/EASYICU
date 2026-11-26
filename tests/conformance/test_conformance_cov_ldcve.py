"""Synthetic tests for enzyme, cardiac marker, and inflammation specs."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcve as mod
from tools.conformance.core import Context

T0, T1, T2 = (
    "TIMESTAMP '2020-01-02 00:00:00'",
    "TIMESTAMP '2020-01-03 00:00:00'",
    "TIMESTAMP '2020-01-02 04:00:00'",
)
DDL = [
    "CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_hosp; CREATE SCHEMA mimiciv_derived",
    f"CREATE TABLE mimiciv_icu.icustays AS SELECT * FROM (VALUES (1,10,100,{T0},TIMESTAMP '2020-01-03 12:00:00'),(2,20,200,{T0},TIMESTAMP '2020-01-02 10:00:00')) t(stay_id,subject_id,hadm_id,intime,outtime)",
    f"CREATE TABLE mimiciv_derived.enzyme AS SELECT * FROM (VALUES (10,100,TIMESTAMP '2020-01-01 22:00:00',4.0,90.0,400.0,120.0),(10,100,{T2},2.5,60.0,250.0,80.0),(10,100,{T1},9.0,300.0,900.0,500.0),(20,200,{T2},80.0,5500.0,25000.0,4000.0),(20,200,TIMESTAMP '2020-01-02 14:00:00',12.0,150.0,500.0,200.0)) t(subject_id,hadm_id,charttime,bilirubin_direct,ggt,ld_ldh,amylase)",
    "CREATE TABLE mimiciv_derived.first_day_lab AS SELECT * FROM (VALUES (1,9.0,300.0,900.0,500.0),(2,80.0,5500.0,25000.0,4000.0)) t(stay_id,bilirubin_direct_max,ggt_max,ld_ldh_max,amylase_max)",
    f"CREATE TABLE mimiciv_derived.cardiac_marker AS SELECT * FROM (VALUES (10,100,{T2},0.0,0.0),(10,100,{T1},999.0,2.5),(20,200,{T2},150000.0,0.45)) t(subject_id,hadm_id,charttime,ntprobnp,troponin_t)",
    f"CREATE TABLE mimiciv_derived.inflammation AS SELECT * FROM (VALUES (10,100,{T2},5.0),(10,100,{T1},40.0)) t(subject_id,hadm_id,charttime,crp)",
    f"CREATE TABLE mimiciv_hosp.labevents AS SELECT * FROM (VALUES (10,100,{T2},50889,5.0,'mg/dL'),(20,200,{T2},50889,0.0,'mg/L'),(20,200,{T2},50883,0.0,'mg/dL')) t(subject_id,hadm_id,charttime,itemid,valuenum,valueuom)",
]
ROWS = [
    ("bili_dir_max", {1: 2.5, 2: 80.0}),
    ("bili_dir_max_stock", {1: 9.0, 2: 80.0}),
    ("ggt_max", {1: 60.0, 2: 5500.0}),
    ("ggt_max_stock", {1: 300.0, 2: 5500.0}),
    ("ldh_max", {1: 250.0, 2: 25000.0}),
    ("ldh_max_stock", {1: 900.0, 2: 25000.0}),
    ("amylase_max", {1: 80.0, 2: 4000.0}),
    ("amylase_max_stock", {1: 500.0, 2: 4000.0}),
    ("ntprobnp_max", {1: 0.0, 2: 150000.0}),
    ("tnt_max", {1: 0.0, 2: 0.45}),
    ("crp_max", {1: 5.0}),
]
DIAG_CASES = [
    ("bili_dir_max", {1: 2.5, 2: 12.0}, "easyicu_plausibility", {1: False, 2: True}),
    (
        "bili_dir_max_stock",
        {1: 4.0, 2: 80.0},
        "stock_end_boundary",
        {1: True, 2: False},
    ),
    (
        "ntprobnp_max",
        {1: 0.0, 2: float("nan")},
        "easyicu_plausibility",
        {1: False, 2: True},
    ),
    ("crp_max", {1: 50.0, 2: 0.0}, "alternate_unit_label", {1: True, 2: False}),
    ("crp_max", {1: 50.0, 2: 0.0}, "reference_plausibility", {1: False, 2: True}),
]


def _spec(name):
    return next(s for s in mod.CONCEPTS if s.name == name)


@pytest.fixture()
def ctx():
    db = duckdb.connect()
    for stmt in DDL:
        db.execute(stmt)
    return Context(db, Path("."), pd.Index([1, 2], name="stay_id"), layer="L1")


def test_inventory_and_window_families():
    assert [s.name for s in mod.CONCEPTS] == [name for name, _ in ROWS]
    assert all(s.aggregation == "max" and s.l1 for s in mod.CONCEPTS)
    assert all(
        s.window == ((-6.0, 24.0) if s.name.endswith("_stock") else (0.0, 24.0))
        for s in mod.CONCEPTS
    )


@pytest.mark.parametrize(("name", "expected"), ROWS)
def test_reducers_and_selectors(ctx, name, expected):
    spec = _spec(name)
    assert spec.reference(ctx, spec).dropna().to_dict() == expected


@pytest.mark.parametrize(("name", "easy_map", "bucket", "want"), DIAG_CASES)
def test_diagnostics_across_families(ctx, name, easy_map, bucket, want):
    spec = _spec(name)
    ref = spec.reference(ctx, spec)
    got = spec.diagnose(ctx, spec, ref, pd.Series(easy_map))[bucket][1]
    assert got.to_dict() == want


def test_diagnostics_skip_layer_pair(ctx):
    ctx.layer = "L1-L2"
    spec = _spec("crp_max")
    assert (
        spec.diagnose(ctx, spec, spec.reference(ctx, spec), pd.Series({1: 50.0})) == {}
    )
