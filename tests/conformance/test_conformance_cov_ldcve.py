"""Synthetic tests for enzyme and cardiac marker specs (ldcve)."""

import importlib
import subprocess
import types
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcve as mod
from tools.conformance.core import Context

F, T, NAN = False, True, float("nan")
DDL = "CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_hosp; CREATE SCHEMA mimiciv_derived; CREATE TABLE mimiciv_icu.icustays AS SELECT * FROM (VALUES (1,10,100,TIMESTAMP '2020-01-02 00:00:00',TIMESTAMP '2020-01-03 12:00:00'),(2,20,200,TIMESTAMP '2020-01-02 00:00:00',TIMESTAMP '2020-01-02 10:00:00')) t(stay_id,subject_id,hadm_id,intime,outtime); CREATE TABLE mimiciv_derived.enzyme AS SELECT * FROM (VALUES (10,100,TIMESTAMP '2020-01-01 22:00:00',4.0,90.0,400.0,120.0),(10,100,TIMESTAMP '2020-01-02 00:00:00',2.5,60.0,250.0,80.0),(10,100,TIMESTAMP '2020-01-03 00:00:00',9.0,300.0,900.0,500.0),(20,200,TIMESTAMP '2020-01-02 04:00:00',80.0,5500.0,25000.0,4000.0),(20,200,TIMESTAMP '2020-01-02 14:00:00',12.0,150.0,500.0,200.0)) t(subject_id,hadm_id,charttime,bilirubin_direct,ggt,ld_ldh,amylase); CREATE TABLE mimiciv_derived.first_day_lab AS SELECT * FROM (VALUES (1,9.0,300.0,900.0,500.0),(2,80.0,5500.0,25000.0,4000.0)) t(stay_id,bilirubin_direct_max,ggt_max,ld_ldh_max,amylase_max); CREATE TABLE mimiciv_derived.cardiac_marker AS SELECT * FROM (VALUES (10,100,TIMESTAMP '2020-01-02 00:00:00',0.0,0.0),(10,100,TIMESTAMP '2020-01-03 00:00:00',999.0,2.5),(20,200,TIMESTAMP '2020-01-02 04:00:00',150000.0,0.45)) t(subject_id,hadm_id,charttime,ntprobnp,troponin_t); CREATE TABLE mimiciv_hosp.labevents AS SELECT * FROM (VALUES (20,200,TIMESTAMP '2020-01-02 04:00:00',50883,0.0,'mg/dL'),(10,100,TIMESTAMP '2020-01-02 04:00:00',50883,2.5,'mg/dL')) t(subject_id,hadm_id,charttime,itemid,valuenum,valueuom)"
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
]
DIAG = [
    ("bili_dir_max", {1: 2.5, 2: 12.0}, "easyicu_plausibility", {1: F, 2: T}),
    ("bili_dir_max", {1: 2.5, 2: 0.0}, "reference_plausibility", {1: F, 2: T}),
    ("bili_dir_max_stock", {1: 4.0, 2: 80.0}, "stock_end_boundary", {1: T, 2: F}),
    ("ntprobnp_max", {1: 0.0, 2: NAN}, "easyicu_plausibility", {1: F, 2: T}),
]
SPECS = {s.name: s for s in mod.CONCEPTS}


@pytest.fixture()
def ctx():
    db = duckdb.connect()
    db.execute(DDL)
    return Context(db, Path("."), pd.Index([1, 2], name="stay_id"), layer="L1")


def test_inventory_and_window_families():
    assert [s.name for s in mod.CONCEPTS] == [n for n, _ in ROWS]
    assert "crp_max" not in SPECS
    for s in mod.CONCEPTS:
        st = s.name.endswith("_stock")
        win = (-6.0, 24.0) if st else (0.0, 24.0)
        assert s.aggregation == "max" and s.window == win
        assert s.l1 is (not st) and (s.kernel is not None) is st


def test_unique_ledger_names_with_ldcov():
    pkg, ours, other = Path(mod.__file__).parent, [s.name for s in mod.CONCEPTS], set()
    for p in sorted(pkg.glob("concepts_*.py")):
        if p.stem != "concepts_cov_ldcve":
            m = importlib.import_module(f"tools.conformance.{p.stem}")
            other.update(s.name for s in getattr(m, "CONCEPTS", ()))
    if not (pkg / "concepts_ldcov.py").exists():
        cmd = [
            "git",
            "-C",
            str(pkg.parents[1]),
            "show",
            "s732/ldcov:tools/conformance/concepts_ldcov.py",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        ns = {"__package__": "tools.conformance"}
        if res.returncode == 0:
            exec(compile(res.stdout, "concepts_ldcov.py", "exec"), ns)
        other |= {s.name for s in ns.get("CONCEPTS", ())} | {"crp_max"}
    assert len(ours) == len(set(ours)) and set(ours).isdisjoint(other)


@pytest.mark.parametrize(("name", "expected"), ROWS)
def test_reducers_and_selectors(ctx, name, expected):
    spec = SPECS[name]
    assert spec.reference(ctx, spec).dropna().to_dict() == expected


def test_stock_kernel_closed_upper_edge():
    spec = SPECS["bili_dir_max_stock"]
    rows = {"stay_id": [1, 1, 1, 2], "charttime": [-6.0, 24.0, 24.01, -6.0]}
    df = pd.DataFrame({**rows, "bili_dir": [3.0, 9.0, 99.0, 7.0]})
    fake = types.SimpleNamespace(load=lambda *a, **k: {"bili_dir": df})
    assert spec.kernel(fake, spec, pd.Index([1, 2])).to_dict() == {1: 9.0, 2: 7.0}
    empty = df.iloc[0:0].astype({"charttime": "datetime64[us]"})
    fake0 = types.SimpleNamespace(load=lambda *a, **k: {"bili_dir": empty})
    assert spec.kernel(fake0, spec, pd.Index([1])).empty


@pytest.mark.parametrize(("name", "easy_map", "bucket", "want"), DIAG)
def test_diagnostics_across_families(ctx, name, easy_map, bucket, want):
    spec, easy = SPECS[name], pd.Series(easy_map)
    ref = spec.reference(ctx, spec)
    assert spec.diagnose(ctx, spec, ref, easy)[bucket][1].to_dict() == want
    ctx.layer = "L1-L2"
    assert spec.diagnose(ctx, spec, ref, easy) == {}
