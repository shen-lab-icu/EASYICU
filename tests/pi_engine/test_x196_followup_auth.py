from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.research_agent.acquisition import hospital_mortality_followup as hmf

HF_OUT = ["hospital_death", "death_time_hours", "hospital_followup_time_hours"]
PANEL = dict(
    exposure_concept="lac", stay="stay_id", time="charttime", concept="concept",
    value="value_num", state="evidence_state", followup_stay="stay_id",
    death="hospital_death", death_time="death_time_hours",
    followup_time="hospital_followup_time_hours",
)


def _ctx(tmp_path, db="miiv", raw=None):
    ws, priv = tmp_path / "ws", tmp_path / "priv"
    for d in ("tables", "results", "figures", "manuscript", "code", "receipts"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    src = {"database": db, "path": str(raw or tmp_path / "raw"), "format": "parquet"}
    cfg = EngineConfig(engine="pi")
    return ToolContext("s", "r", ws, src, cfg, ws / "g.jsonl", private_dir=priv)


def _b(ctx, **kw):
    return dispatch("pe_data_build_table", {"name": "t", **kw}, ctx)


def _miiv(root, n=24):
    root.mkdir(parents=True, exist_ok=True)
    stays, t0 = list(range(1, n + 3)), pd.Timestamp("2020-01-01")
    h36, h48 = t0 + pd.Timedelta(hours=36), t0 + pd.Timedelta(hours=48)
    hadm = [100 + s for s in stays]
    icu = pd.DataFrame({"stay_id": stays, "hadm_id": hadm, "intime": t0})
    dt = [t0 if i == 0 else (h36 if i < n // 2 else pd.NaT) for i in range(n)]
    dt += [t0 - pd.Timedelta(hours=2), pd.NaT]
    flags = [int(i < n // 2) for i in range(n)] + [1, 0]
    adm = pd.DataFrame(
        {"hadm_id": hadm, "dischtime": [h48] * n + [h36, pd.NaT], "deathtime": dt}
        | {"hospital_expire_flag": flags}
    )
    icu.to_parquet(root / "icustays.parquet", index=False)
    adm.to_parquet(root / "admissions.parquet", index=False)
    return icu, adm, stays


def _eicu(root, n=24):
    root.mkdir(parents=True, exist_ok=True)
    stays = list(range(1, n + 2))
    st = ["Expired" if i < n // 2 else "Alive" for i in range(n)] + ["Unknown"]
    off = [0 if i == 0 else (1800 if i < n // 2 else 2880) for i in range(n)] + [600]
    cols = {"patientunitstayid": stays, "hospitaldischargeoffset": off}
    pat = pd.DataFrame(cols | {"hospitaldischargestatus": st})
    pat.to_parquet(root / "patient.parquet", index=False)
    return pat, stays


def _stub(mp, stays, db="miiv"):
    mp.setattr(tools_data, "verified_public_demo_raw", lambda _p: SimpleNamespace(database=db))
    flow = {"source_icu_stays": {"n": len(stays)}}
    mp.setattr(tools_data, "_select_stays", lambda *_: (list(stays), dict(flow)))
    mp.setattr(tools_data, "group_raw_stays", lambda *_: (_ for _ in ()).throw(ValueError()))


def test_pass_source_gate_hosted_fixed_horizon_and_feasibility(tmp_path, monkeypatch):
    ctx, seen = _ctx(tmp_path), []
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _p: None)
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: seen.append(1))
    for out in (["followup_days_28d"], HF_OUT):
        r = _b(ctx, outcomes=out)
        assert r["status"] == "error" and r["files"] == [] and not seen
    monkeypatch.setattr(
        tools_data, "verified_public_demo_raw", lambda _p: SimpleNamespace(database="eicu")
    )
    assert _b(ctx, outcomes=HF_OUT)["status"] == "error"
    ws = EngineWorkspace(tmp_path / "cop", "p", "s")
    snap = {"binding": "evaluator_snapshot", "database": "miiv", "path": str(tmp_path)}
    with pytest.raises(ValueError, match="evaluator_snapshot_hosted_refused"):
        ws.create_run("s", "r1", snap, EngineConfig(engine="pi"))
    for db in ("eicu", "hirid"):
        _stub(monkeypatch, [1], db)
        r = _b(_ctx(tmp_path, db), outcomes=["followup_days_28d"])
        assert r["status"] == "error" and "structurally unavailable" in r["summary"]
    row = {"stay_id": [1], "hospital_death": [0], "death_time_hours": [np.nan]}
    row |= {"hospital_followup_time_hours": [24.0], "followup_days_28d": [28.0]}
    pd.DataFrame(row).to_parquet(ctx.workspace / "tables/t.parquet", index=False)
    for col in ("followup_days_28d", *HF_OUT):
        q = {"strategy": "availability", "concepts": [col], "databases": ["miiv"], "table": "t"}
        r = dispatch("pe_data_sources", q, ctx)
        assert r["status"] == "error" and "non-outcome" in r["summary"]


def test_pass_panel_path_isolation(tmp_path):
    ctx, ext = _ctx(tmp_path), tmp_path / "outside.parquet"
    t = {"stay_id": range(20), "charttime": 0.0, "concept": "lac", "value_num": 1.0}
    pd.DataFrame(t | {"evidence_state": "direct_observed"}).to_parquet(
        ctx.workspace / "tables/traj.parquet", index=False
    )
    f = {"stay_id": range(20), "hospital_death": [0, 1] * 10}
    f |= {"death_time_hours": [np.nan, 5.0] * 10, "hospital_followup_time_hours": 10.0}
    pd.DataFrame(f).to_parquet(ext, index=False)
    (ctx.workspace / "tables/link.parquet").symlink_to(ext)
    for bad in (str(ext), "../outside.parquet", "results/f.parquet", "tables/link.parquet"):
        args = {"table_path": "tables/traj.parquet", "model": PANEL | {"followup_path": bad}}
        r = dispatch("pe_methods_time_varying_panel", args, ctx)
        assert r["status"] == "error" and r["files"] == []


@pytest.mark.parametrize("db", ["miiv", "miiv_demo", "eicu", "eicu_demo"])
def test_hospital_followup_parity_guard_and_panel_consumer(tmp_path, monkeypatch, db):
    raw, is_e = tmp_path / "raw", db.startswith("eicu")
    if is_e:
        pat, stays = _eicu(raw)
        exp = hmf.derive_eicu_hospital_mortality_followup(pat, database=db).frame
        exp = exp.rename(columns={"stay_id": "patientunitstayid"})
        id_col, vdb, fam = "patientunitstayid", db, "eicu"
    else:
        icu, adm, stays = _miiv(raw)
        exp = hmf.derive_mimic_iv_hospital_mortality_followup(icu, adm).frame
        id_col, vdb, fam = "stay_id", "miiv", "mimic_iv"
    _stub(monkeypatch, stays, db=vdb)
    ctx = _ctx(tmp_path, db=db, raw=raw)
    res = _b(ctx, name="hf", outcomes=HF_OUT)
    assert res["status"] == "ok" and res["guard"] == "passed"
    assert res["data"]["hospital_followup"]["database"] == fam
    assert res["data"]["cohort_flow"]["hospital_followup"] == {"n": 20, "excluded": "<10"}
    got = pd.read_parquet(ctx.workspace / "tables/hf.parquet")
    pd.testing.assert_frame_equal(
        got[[id_col, *HF_OUT]].reset_index(drop=True), exp.reset_index(drop=True)
    )
    assert float(got.loc[got[id_col] == 1, "death_time_hours"].iloc[0]) == 0.0
    if not is_e:
        tr = {"stay_id": got["stay_id"], "charttime": 1.0, "concept": "lac"}
        tr |= {"value_num": 2.0, "evidence_state": "direct_observed"}
        pd.DataFrame(tr).to_parquet(ctx.workspace / "tables/traj.parquet", index=False)
        args = {"table_path": "tables/traj.parquet", "model": PANEL | {"followup_path": "tables/hf.parquet"}}
        p = dispatch("pe_methods_time_varying_panel", args, ctx)
        assert p["status"] == "ok" and p["guard"] == "passed"


def test_hospital_followup_landmark_empty_dtypes_and_refusals(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _, _, stays = _miiv(raw)
    ctx = _ctx(tmp_path, "miiv", raw)
    cases = (([float(s) for s in stays[:24]], True), ([], True), ([True, False], False), ([9999], False))
    for s_ids, ok in cases:
        _stub(monkeypatch, s_ids, "miiv")
        r = _b(ctx, outcomes=HF_OUT)
        assert (r["status"] == "ok" and r["guard"] == "passed") if ok else r["error_code"] == "pe_table_failed"
    lm_fn = lambda t, f, *a: (t.assign(los_icu=3.0, icu_death=False, icu_death_time_hours=np.nan), "recorded")  # noqa: E731
    monkeypatch.setattr(tools_data, "_landmark_cohort", lm_fn)
    _stub(monkeypatch, stays[1:24], "miiv")
    lm = _b(ctx, name="lm", landmark_hours=12.0, outcomes=HF_OUT)
    assert lm["status"] == "ok" and lm["data"]["landmark"]["time_columns"]["hospital_followup_time_hours"] == "hours"
    _stub(monkeypatch, [1], "miiv")
    assert _b(ctx, name="lm2", landmark_hours=12.0, outcomes=HF_OUT)["error_code"] == "pe_column_unavailable"
    seen = []
    for db in ("mimic", "mimic_demo", "aumc", "sic", "hirid"):
        monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _p, d=db: SimpleNamespace(database=d))
        monkeypatch.setattr(tools_data, "_select_stays", lambda *_: seen.append(1))
        r = _b(_ctx(tmp_path, db), name="bd", outcomes=HF_OUT)
        assert r["error_code"] == "pe_table_failed" and r["data"]["error_class"] == "RawSourceAuthorityError" and not seen
    link = tmp_path / "link_raw"
    link.symlink_to(raw, target_is_directory=True)
    _stub(monkeypatch, [1, 2], "miiv")
    assert _b(_ctx(tmp_path, "miiv", link), outcomes=HF_OUT)["error_code"] == "pe_table_failed"
    bad = tmp_path / "bad_sch"
    bad.mkdir()
    pd.DataFrame({"stay_id": [1], "hadm_id": [1], "intime": [pd.Timestamp("2020-01-01")]}).to_parquet(bad / "icustays.parquet", index=False)
    pd.DataFrame({"hadm_id": [1], "hospital_expire_flag": [0]}).to_parquet(bad / "admissions.parquet", index=False)
    assert _b(_ctx(tmp_path, "miiv", bad), outcomes=HF_OUT)["error_code"] == "pe_table_failed"
    assert _b(ctx, concepts=[{"key": "hospital_death"}])["status"] == "error"
    win = {"start_hours": 0, "end_hours": 24}
    assert _b(ctx, outcomes=[{"key": "hospital_death", "window": win, "aggregation": "max"}])["status"] == "error"
    crit = [{"action": "include", "key": "hospital_death", "window": win, "missing_policy": "exclude"}]
    assert _b(ctx, population={"criteria": crit}, outcomes=["death"])["error_code"] == "pe_criterion_window"
