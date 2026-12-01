"""S3054 Shard-2 carryover verification tests for pi_engine tools (rows 35, 38)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.methods.target_trial import (
    check_time_zero,
    evaluate_dynamic_regime,
    reconcile_eligibility,
)

_IPW_MODEL = json.loads(
    '{"outcome":"event","exposure":"exposure","estimator":"logistic",'
    '"model_terms":['
    '{"name":"exposure","role":"exposure","coding":"binary","levels":["0","1"],'
    '"reference_level":"0","transform":"treatment_contrast"},'
    '{"name":"cov","role":"covariate","coding":"continuous","transform":"identity"},'
    '{"name":"hr","role":"covariate","coding":"continuous","transform":"identity"}],'
    '"dependence":{"variance_estimator":"cluster_robust","cluster_unit":"patient",'
    '"group_source":"patient_key","group_derivation":"identity"}}'
)
_TRIAL_MODEL = json.loads(
    '{"inclusions":["inc_adult"],"exclusions":["exc_prior"],"time_zero":"t0",'
    '"event_time":"event_t","treatment":"treat","known_at_zero":"known_t0",'
    '"treatment_time":"treat_t","grace_period_days":1.0,'
    '"regime":{"outcome":"outcome","recommended":"rec","covariates":["x1","x2"],"ci_level":0.95}}'
)


def _ctx(tmp_path: Path, db: str = "miiv") -> ToolContext:
    work, raw = tmp_path / f"w_{db}", tmp_path / f"r_{db}"
    work.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    src = {"database": db, "path": str(raw), "format": "parquet"}
    cfg = EngineConfig(engine="pi")
    return ToolContext("s2", "r2", work, src, cfg, work / "g.jsonl", private_dir=work)


def _build(
    tmp_path: Path,
    mp: pytest.MonkeyPatch,
    db: str,
    stays: list[int],
    pkeys: list[str] | None,
    inc_key: bool,
) -> tuple[ToolContext, dict]:
    ctx = _ctx(tmp_path, db)
    hr = np.random.default_rng(17).normal(85.0, 10.0, size=len(stays))

    def _load(col, _db, _src, id_col, st):
        return pd.DataFrame({id_col: st, col.key: hr[: len(st)]}), None

    def _group(*_a, **_k):
        if pkeys is None:
            raise ValueError("Verified patient grouping unavailable.")
        fr = pd.DataFrame({"stay_id": stays, "patient_key": pkeys})
        return SimpleNamespace(frame=fr, receipt={"source": "raw", "verified": True})

    demo = SimpleNamespace(database=db)
    mp.setattr(tools_data, "_select_stays", lambda *_a: (list(stays), {}))
    mp.setattr(tools_data, "_load_column", _load)
    mp.setattr(tools_data, "verified_public_demo_raw", lambda _s: demo)
    mp.setattr(tools_data, "group_raw_stays", _group)
    args = {
        "name": f"c_{db}_{int(inc_key)}",
        "population": {"adult": False, "icu_stays": "all"},
        "concepts": [{"key": "hr"}],
        "outcomes": [],
        "include_patient_key": inc_key,
    }
    return ctx, dispatch("pe_data_build_table", args, ctx)


def _cox(path: str) -> dict:
    m = {"duration": "duration", "event": "event", "covariates": ["exposure", "hr"]}
    return {"table_path": path, "model": {**m, "patient_cluster": "patient_key"}}


def _copy_cols(src: pd.DataFrame, target: Path) -> None:
    df = pd.read_parquet(target)
    for col in ("exposure", "duration", "event"):
        df[col] = src[col].to_numpy()
    df.to_parquet(target, index=False)


def test_row35_cohort_analysis_unit_and_verified_clustering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 35: resolve cohort analysis unit and verified patient-grouping clustering."""
    n = 120
    stays = list(range(1, n + 1))
    repeated = [f"pt_{(i // 2) + 1:03d}" for i in range(n)]
    unique = [f"pt_{i + 1:03d}" for i in range(n)]

    # 1) Multi-stay cohort with verified patient grouping -> stay unit + clustered SEs
    ctx_m, built_m = _build(tmp_path, monkeypatch, "miiv", stays, repeated, True)
    assert built_m["status"] == "ok"
    dm = built_m["data"]
    got_m = (dm["analysis_unit"], dm["patient_identity_available"], dm["n_patients"])
    assert got_m == ("icu_stay", True, n // 2)
    assert "patient_key" not in dm["columns"]

    p_m = ctx_m.workspace / dm["path"]
    df_m = pd.read_parquet(p_m)
    assert "patient_key" in df_m.columns
    rng = np.random.default_rng(35)
    df_m["exposure"] = np.tile([0.0, 1.0], n // 2)
    df_m["cov"] = rng.normal(0.0, 1.0, size=n)
    df_m["duration"] = rng.uniform(1.0, 20.0, size=n)
    df_m["event"] = np.tile([0, 0, 1, 1], n // 4)
    df_m.loc[df_m.index[::5], "cov"] = np.nan
    df_m.to_parquet(p_m, index=False)

    cox_m = dispatch("pe_methods_cox", _cox(dm["path"]), ctx_m)
    assert cox_m["status"] == "ok"
    assert cox_m["data"]["estimates"][0]["method"] == "cox_ph_patient_sandwich"
    ipw = dispatch(
        "pe_methods_ipw_missing", {"table_path": dm["path"], "model": _IPW_MODEL}, ctx_m
    )
    assert ipw["status"] == "ok"

    # 2) One stay per patient -> verified 1:1 identity & non-clustered Cox
    ctx_o, built_o = _build(tmp_path, monkeypatch, "eicu", stays, unique, True)
    assert built_o["status"] == "ok"
    do = built_o["data"]
    got_o = (do["analysis_unit"], do["patient_identity_available"], do["n_patients"])
    assert got_o == ("icu_stay", True, n)
    _copy_cols(df_m, ctx_o.workspace / do["path"])
    cox_o = dispatch("pe_methods_cox", _cox(do["path"]), ctx_o)
    assert cox_o["status"] == "ok"
    assert cox_o["data"]["estimates"][0]["method"] == "cox_ph"

    # 3) Unavailable identity (hirid) -> row unit, identity False, fail-closed key & cluster
    ctx_h, built_h = _build(tmp_path, monkeypatch, "hirid", stays, None, False)
    assert built_h["status"] == "ok"
    dh = built_h["data"]
    assert (dh["analysis_unit"], dh["patient_identity_available"]) == ("row", False)
    _, refused = _build(tmp_path, monkeypatch, "hirid", stays, None, True)
    assert refused["status"] == "error"
    _copy_cols(df_m, ctx_h.workspace / dh["path"])
    assert dispatch("pe_methods_cox", _cox(dh["path"]), ctx_h)["status"] == "error"


def test_row38_target_trial_eligibility_time_zero_violations_and_regime(
    tmp_path: Path,
) -> None:
    """Row 38: sequential eligibility, all time-zero violations fail-closed, dynamic regime."""
    ctx = _ctx(tmp_path, "miiv")
    n = 80
    rng = np.random.default_rng(38)
    x1, x2 = rng.normal(0.0, 1.0, size=n), rng.normal(0.0, 1.0, size=n)
    treat = rng.binomial(1, 0.5, size=n)
    logit = -0.3 + 0.5 * x1 - 0.4 * treat + 0.3 * x2
    cols = {
        "stay_id": np.arange(1, n + 1),
        "inc_adult": np.r_[np.zeros(10, bool), np.ones(n - 10, bool)],
        "exc_prior": np.r_[
            np.zeros(10, bool), np.ones(10, bool), np.zeros(n - 20, bool)
        ],
        "t0": np.full(n, 2.0),
        "event_t": np.full(n, 10.0),
        "treat": treat,
        "known_t0": np.ones(n, dtype=bool),
        "treat_t": np.where(treat == 1, 2.5, np.nan),
        "outcome": rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))),
        "rec": (x1 > 0.0).astype(int),
        "x1": x1,
        "x2": x2,
    }
    df = pd.DataFrame(cols)
    rel = "tables/trial_clean.parquet"
    (ctx.workspace / rel).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ctx.workspace / rel, index=False)

    res = dispatch(
        "pe_methods_target_trial", {"table_path": rel, "model": _TRIAL_MODEL}, ctx
    )
    assert res["status"] == "ok"
    data = res["data"]
    ref_e = reconcile_eligibility(
        df,
        inclusions={"inc_adult": df["inc_adult"]},
        exclusions={"exc_prior": df["exc_prior"]},
    )
    sel = df.iloc[list(ref_e.analysis_positions)]
    ref_t0 = check_time_zero(
        sel,
        time_zero_col="t0",
        event_time_col="event_t",
        group_col="treat",
        group_known_at_time_zero=sel["known_t0"],
        treatment_time_col="treat_t",
        grace_period_days=1.0,
    )
    ref_r = evaluate_dynamic_regime(
        sel[["x1", "x2"]], sel["treat"], sel["outcome"], sel["rec"], ci_level=0.95
    )
    assert data["n"] == ref_t0.n
    e1, e2 = data["eligibility"]["step_1"], data["eligibility"]["step_2"]
    assert (e1["kind"], e1["removed_n"]) == ("inclusion", 10)
    assert (e2["kind"], e2["removed_n"]) == ("exclusion", 10)
    assert data["regime"]["estimate"] == pytest.approx(ref_r.value, rel=1e-4)
    assert data["regime"]["ci_low"] == pytest.approx(ref_r.ci_low, rel=1e-4)
    assert data["regime"]["ci_high"] == pytest.approx(ref_r.ci_high, rel=1e-4)

    m25 = df.index == 25
    bad_frames = {
        "known_t0": df.assign(known_t0=np.where(m25, False, df["known_t0"])),
        "event_t": df.assign(event_t=np.where(m25, 0.5, df["event_t"])),
        "prevalent": df.assign(
            treat=np.where(m25, 1, df["treat"]),
            treat_t=np.where(m25, 0.5, df["treat_t"]),
        ),
        "grace": df.assign(
            treat=np.where(m25, 1, df["treat"]),
            treat_t=np.where(m25, 5.0, df["treat_t"]),
        ),
    }
    no_reg = {**_TRIAL_MODEL, "regime": None}
    for label, bad_df in bad_frames.items():
        bad_rel = f"tables/trial_{label}.parquet"
        bad_df.to_parquet(ctx.workspace / bad_rel, index=False)
        args = {"table_path": bad_rel, "model": no_reg}
        assert dispatch("pe_methods_target_trial", args, ctx)["status"] == "error", (
            label
        )
        assert ctx.guard_log.exists()
