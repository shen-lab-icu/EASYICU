"""Synthetic tests for enzyme and cardiac marker specs (ldcve)."""

import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcve as mod, core

F, T, NAN, RP = False, True, float("nan"), "reference_plausibility"
SPECS, ROWS = {s.name: s for s in mod.CONCEPTS}, []
DDL = "CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_hosp; CREATE SCHEMA mimiciv_derived; CREATE TABLE mimiciv_icu.icustays AS SELECT * FROM (VALUES (1,10,100,TIMESTAMP '2020-01-02 00:00:00',TIMESTAMP '2020-01-03 12:00:00'),(2,20,200,TIMESTAMP '2020-01-02 00:00:00',TIMESTAMP '2020-01-02 10:00:00')) t(stay_id,subject_id,hadm_id,intime,outtime); CREATE TABLE mimiciv_derived.enzyme AS SELECT * FROM (VALUES (10,100,TIMESTAMP '2020-01-01 22:00:00',4.0,90.0,400.0,120.0),(10,100,TIMESTAMP '2020-01-02 00:00:00',2.5,60.0,250.0,80.0),(10,100,TIMESTAMP '2020-01-03 00:00:00',9.0,300.0,900.0,500.0),(20,200,TIMESTAMP '2020-01-02 04:00:00',80.0,5500.0,25000.0,4000.0),(20,200,TIMESTAMP '2020-01-02 14:00:00',12.0,150.0,500.0,200.0)) t(subject_id,hadm_id,charttime,bilirubin_direct,ggt,ld_ldh,amylase); CREATE TABLE mimiciv_derived.first_day_lab AS SELECT * FROM (VALUES (1,9.0,300.0,900.0,500.0),(2,80.0,5500.0,25000.0,4000.0)) t(stay_id,bilirubin_direct_max,ggt_max,ld_ldh_max,amylase_max); CREATE TABLE mimiciv_derived.cardiac_marker AS SELECT * FROM (VALUES (10,100,TIMESTAMP '2020-01-02 00:00:00',0.0,0.0),(10,100,TIMESTAMP '2020-01-03 00:00:00',999.0,2.5),(20,200,TIMESTAMP '2020-01-02 04:00:00',150000.0,0.45)) t(subject_id,hadm_id,charttime,ntprobnp,troponin_t); CREATE TABLE mimiciv_hosp.labevents AS SELECT * FROM (VALUES (20,200,TIMESTAMP '2020-01-02 04:00:00',50883,0.0,'mg/dL'),(20,200,TIMESTAMP '2020-01-02 04:00:00',50927,1.0,'U/L'),(20,200,TIMESTAMP '2020-01-02 04:00:00',50954,2.0,'U/L'),(20,200,TIMESTAMP '2020-01-02 04:00:00',50867,3.0,'U/L'),(10,100,TIMESTAMP '2020-01-02 04:00:00',50883,2.5,'mg/dL')) t(subject_id,hadm_id,charttime,itemid,valuenum,valueuom)"
_R = "bili_dir:2.5:9:80 ggt:60:300:5500 ldh:250:900:25000 amylase:80:500:4000"
DIAG = [
    ("bili_dir_max", {1: 2.5, 2: 12.0}, "easyicu_plausibility", {1: F, 2: T}),
    ("bili_dir_max_stock", {1: 4.0, 2: 80.0}, "stock_end_boundary", {1: T, 2: F}),
    ("ntprobnp_max", {1: 0.0, 2: NAN}, "easyicu_plausibility", {1: F, 2: T}),
    ("tnt_max", {1: 0.0, 2: 0.45}, RP, {1: F, 2: F}),
]
for _i, _w in enumerate(_R.split()):
    _k, _x, _y, _c = _w.split(":")
    ROWS.append((f"{_k}_max", {1: float(_x), 2: float(_c)}))
    ROWS.append((f"{_k}_max_stock", {1: float(_y), 2: float(_c)}))
    DIAG.append((f"{_k}_max", {1: float(_x), 2: float(_i)}, RP, {1: F, 2: T}))
ROWS += [("ntprobnp_max", {1: 0.0, 2: 150000.0}), ("tnt_max", {1: 0.0, 2: 0.45})]
GATE = "/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD/agy_ldcve/FULL_CMD.sh"


@pytest.fixture()
def ctx():
    db = duckdb.connect().execute(DDL)
    return core.Context(db, Path("."), pd.Index([1, 2], name="stay_id"), layer="L1")


def test_unique_ledger_names_with_ldcov():
    pkg, ours, other = Path(mod.__file__).parent, [s.name for s in mod.CONCEPTS], set()
    assert ours == [n for n, _ in ROWS] and "crp_max" not in SPECS
    for s in mod.CONCEPTS:
        st, win = s.name.endswith("_stock"), (0.0, 24.0)
        assert s.aggregation == "max" and s.window == ((-6.0, 24.0) if st else win)
        assert s.l1 is (not st) and (s.kernel is not None) is st
    for p in pkg.glob("concepts_*.py"):
        if p.stem != "concepts_cov_ldcve":
            m = __import__(f"tools.conformance.{p.stem}", fromlist=["CONCEPTS"])
            other.update(s.name for s in getattr(m, "CONCEPTS", ()))
    if not (pkg / "concepts_ldcov.py").exists():
        ref = "s732/ldcov:tools/conformance/concepts_ldcov.py"
        cmd = ["git", "-C", str(pkg.parents[1]), "show", ref]
        res = subprocess.run(cmd, capture_output=True, text=True)
        ns = {"__package__": "tools.conformance"}
        res.returncode or exec(compile(res.stdout, "concepts_ldcov.py", "exec"), ns)
        other |= {s.name for s in ns.get("CONCEPTS", ())} | {"crp_max"}
    assert len(ours) == len(set(ours)) and set(ours).isdisjoint(other)


@pytest.mark.parametrize(("name", "expected"), ROWS)
def test_reducers_and_selectors(ctx, name, expected):
    assert SPECS[name].reference(ctx, SPECS[name]).dropna().to_dict() == expected


def test_stock_kernel_closed_upper_edge():
    s = SPECS["bili_dir_max_stock"]
    rows = {"stay_id": [1, 1, 1, 2], "charttime": [-6.0, 24.0, 24.01, -6.0]}
    df = pd.DataFrame({**rows, "bili_dir": [3.0, 9.0, 99.0, 7.0]})
    df0 = df.iloc[0:0].astype({"charttime": "datetime64[us]"})
    for f, want in ((df, {1: 9.0, 2: 7.0}), (df0, {})):
        fake = type("C", (), {"load": lambda _, *a, f=f, **k: {"bili_dir": f}})()
        assert s.kernel(fake, s, pd.Index([1, 2])).to_dict() == want


@pytest.mark.parametrize(("name", "easy_map", "bucket", "want"), DIAG)
def test_diagnostics_across_families(ctx, name, easy_map, bucket, want):
    s, easy = SPECS[name], pd.Series(easy_map)
    if mod.SPECS[s.key][0] == "cardiac_marker":
        ctx.db.execute("DROP TABLE mimiciv_hosp.labevents")
        assert mod.SPECS[s.key][2] is None
    assert s.diagnose(ctx, s, s.reference(ctx, s), easy)[bucket][1].to_dict() == want
    ctx.layer = "L1-L2"
    assert s.diagnose(ctx, s, s.reference(ctx, s), easy) == {}


def test_inbox_gate_whole_line_only(monkeypatch):
    txt = Path(GATE).read_text() if Path(GATE).is_file() else pytest.skip("no gate")
    assert 'WT="${WT:-$PWD}"' in txt and "wt_s732ldcve" not in txt
    code = txt.split("<<'PY' || exit 3\n", 1)[1].split("\nPY\n", 1)[0]
    of, r, c, mp = Path.is_file, Path.read_text, [""], monkeypatch
    mp.setattr(sys, "argv", ["gate", "i"])
    mp.setattr(Path, "is_file", lambda s: s.name == "i" or of(s))
    mp.setattr(Path, "read_text", lambda s, **k: c[0] if s.name == "i" else r(s, **k))
    gc = "HOLD\nWaiting for FULLDATA_GO\n|3;HOLD\nno FULLDATA_GO has been issued\n|3;[lane D] FULLDATA_GO\n|3;HOLD\nFULLDATA_GO\n|0"
    for item in gc.split(";"):
        c[0], want = item.split("|")[0], int(item.split("|")[1])
        try:
            exec(compile(code, "gate", "exec"), {})
            assert want == 0
        except SystemExit as exc:
            assert exc.code == want


@pytest.mark.parametrize("time_dtype", ["datetime64[us]", "timedelta64[ns]"])
def test_ggt_l1_empty_datetimelike_window(monkeypatch, time_dtype):
    from types import SimpleNamespace

    from easyicu.pi_engine import tools_data
    from tools.conformance import core

    spec = next(spec for spec in core.discover() if spec.name == "ggt_max")
    batch = pd.Index([1], name=core.ID)
    frame = pd.DataFrame(
        {
            core.ID: pd.Series(dtype="int64"),
            "charttime": pd.Series(dtype=time_dtype),
            "ggt": pd.Series(dtype="float64"),
        }
    )
    item = SimpleNamespace(data=frame, index_column="charttime", value_column="ggt")

    def load(*args, **kwargs):
        return {"ggt": item}

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    ctx = SimpleNamespace(source=None, load=load)

    results, errors = {"L1": []}, {}
    core.run_layers(ctx, spec, batch, results, errors)

    assert errors == {}
    assert len(results["L1"]) == 1
    assert results["L1"][0].empty
    assert results["L1"][0].name == "ggt"
