import io
import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from easyicu.scores.comorbidity import flag_comorbidities
from tools.conformance import concepts_charlson_ldchar as mod
from tools.conformance import core

_G = "/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD/agy_ldchar/FULL_CMD.sh"
_DX = "hadm_id,icd_code,icd_version\n10,4100,9\n20,I210,10\n30,5835,9\n40,N189,10\n50,2500,9\n50,2504,9\n60,1959,9\n80,4100,9\n90,4100,9\n"
_RW = "stay_id,hadm_id,age,myocardial_infarct,renal_disease,diabetes_without_cc,diabetes_with_cc,malignant_cancer,metastatic_solid_tumor,charlson_comorbidity_index\n1,10,50,1,0,0,0,0,0,1\n2,20,60,1,0,0,0,0,0,2\n3,30,40,0,1,0,0,0,0,2\n4,40,81,0,1,0,0,0,0,6\n5,50,70,0,0,1,1,0,0,4\n6,60,45,0,0,0,0,0,0,0\n7,70,80,0,0,0,0,0,0,3\n8,80,,1,0,0,0,0,0,5\n9,90,,1,0,0,0,0,0,5\n"
_DDL = "CREATE SCHEMA mimiciv_icu;CREATE SCHEMA mimiciv_hosp;CREATE SCHEMA mimiciv_derived;CREATE TABLE mimiciv_hosp.diagnoses_icd AS SELECT * FROM dx_s;CREATE TABLE mimiciv_icu.icustays AS SELECT stay_id,hadm_id FROM r_s;CREATE TABLE mimiciv_derived.age AS SELECT hadm_id,age FROM r_s WHERE hadm_id!=90;CREATE TABLE mimiciv_derived.charlson AS SELECT * EXCLUDE (stay_id,age) FROM r_s"
_BAD = "HOLD\nWaiting for FULLDATA_GO\n|HOLD\nno FULLDATA_GO issued\n|[lane D] FULLDATA_GO\n|FULLDATA_GO\nHOLD\n|HOLD\nFULLDATA_GO\nIO_HOLD\n"


def test_positive_and_boundaries(monkeypatch):
    con, df = duckdb.connect(":memory:"), pd.read_csv(io.StringIO(_RW))
    dx = pd.read_csv(io.StringIO(_DX), dtype={"icd_code": str})
    con.register("dx_s", dx).register("r_s", df).execute(_DDL)
    kw = {"id_col": "hadm_id", "code_col": "icd_code", "version_col": "icd_version"}
    fl = flag_comorbidities(dx, system="charlson", **kw)
    ez = df[["stay_id", "hadm_id"]].merge(fl).drop(columns="hadm_id")
    monkeypatch.setattr(mod, "load_comorbidity", lambda *a, **k: ez)
    ctx = core.Context(con, Path("."), pd.Index(df["stay_id"]), layer="L2")
    ez_i, by = ez.set_index("stay_id"), {s.name: s for s in mod.CONCEPTS}
    assert set(by) == set(mod.ROWS) and len(by) == 4
    defs = [s.definition for s in mod.CONCEPTS]
    assert all("DEFINITION_DIFFERENCE" in x and "MATCH" not in x for x in defs)
    ref = by["charlson_index"].reference(ctx, by["charlson_index"])
    sm = by["charlson_mi"]
    rm, mi = sm.reference(ctx, sm), mod._comp_kernel(ctx, sm, list(ctx.stays))
    assert ref.tolist() == [1, 2, 2, 6, 4, 0, 3, 5, 5]
    assert rm.tolist() == [1, 1, 0, 0, 0, 0, 0, 1, 1]
    assert list(mi[mi == 1].index) == [1, 2, 8, 9]
    d = mod._diagnose(ctx, by["charlson_index"], ref, ez_i["charlson_index"])
    assert list(d["age_points_omitted"][1][lambda s: s].index) == [2, 4, 5, 8]
    assert list(d["icd9_codeset_diff"][1][lambda s: s].index) == [3, 6]
    assert list(d["no_diagnosis_inner_join"][1][lambda s: s].index) == [7]
    edges = pd.Series([50, 51, 60, 61, 70, 71, 80, 81])
    assert mod.age_points(edges).tolist() == [0, 1, 1, 2, 2, 3, 3, 4]
    na_s = pd.Series([50.0, float("nan"), float("nan")])
    ap = mod.age_points(na_s, pd.Series([True, True, False]))
    assert ap.iloc[0] == 0 and ap.iloc[1] == 4 and pd.isna(ap.iloc[2])
    sr, sd = by["charlson_renal"], by["charlson_diab"]
    rr, er = sr.reference(ctx, sr), mod._comp_kernel(ctx, sr, list(ctx.stays))
    assert rr.tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 0]
    assert (er.loc[3], er.loc[4]) == (0, 1)
    assert mod._diagnose(ctx, sr, rr, er)["icd9_codeset_diff"][1].loc[3]
    rd, ed = sd.reference(ctx, sd), mod._comp_kernel(ctx, sd, list(ctx.stays))
    assert mod._diagnose(ctx, sd, rd, ed)["hierarchy_flag_override"][1].loc[5]


def test_comp_kernel_schema_error(monkeypatch):
    by = {s.name: s for s in mod.CONCEPTS}
    ctx = core.Context(None, Path("."), pd.Index([1, 2]), layer="L2")
    monkeypatch.setattr(mod, "load_comorbidity", lambda *a, **k: pd.DataFrame())
    assert mod._comp_kernel(ctx, by["charlson_mi"], [1]).empty
    bad = pd.DataFrame({"stay_id": [1], "other": [1]})
    monkeypatch.setattr(mod, "load_comorbidity", lambda *a, **k: bad)
    with pytest.raises(KeyError):
        mod._comp_kernel(ctx, by["charlson_mi"], [1, 2])


def test_inbox_gate_whole_line_only(tmp_path):
    p_g = Path(_G)
    if not p_g.is_file():
        pytest.skip("FULL_CMD.sh absent")
    code = p_g.read_text().split("<<'PY' || exit 3\n", 1)[1].split("\nPY\n", 1)[0]
    cases = [(b, 3) for b in _BAD.split("|")] + [("HOLD\nFULLDATA_GO\n", 0)]
    for i, (txt, want) in enumerate(cases):
        f = tmp_path / f"i{i}"
        f.write_text(txt)
        cmd = [sys.executable, "-c", code, str(f)]
        assert subprocess.run(cmd, check=False).returncode == want
