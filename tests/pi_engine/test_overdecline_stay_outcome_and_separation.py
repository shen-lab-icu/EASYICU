from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from easyicu.pi_engine import tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.robustness.estimators import fit_estimator
from easyicu.research_agent.robustness.ipw_missing import compute_selection_ipw
from easyicu.table import ICUTable


def _ctx(tmp_path):
    ws = tmp_path / "ws"
    (ws / "tables").mkdir(parents=True)
    src = {"database": "eicu", "path": str(tmp_path), "binding": "demo"}
    return ToolContext("s", "r", ws, src, EngineConfig(engine="pi"), ws / "g.jsonl")


@pytest.mark.parametrize("landmark_hours", [None, 24])
def test_stay_outcome_with_companion_time_index_builds_without_window(
    tmp_path, monkeypatch, landmark_hours
):
    ctx, stays = _ctx(tmp_path), list(range(101, 141))
    id_col = "patientunitstayid"
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="eicu"),
    )
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda _: id_col)
    icu_df = pd.DataFrame(
        {
            id_col: stays,
            "icu_death": [i % 5 == 0 for i in range(40)],
            "icu_death_time_hours": [48.0 if i % 5 == 0 else np.nan for i in range(40)],
        }
    )
    monkeypatch.setattr(
        tools_data.icu_mortality, "load_icu_death", lambda *a, **kw: icu_df
    )

    def _load(keys, **kw):
        k = keys if isinstance(keys, str) else keys[0]
        if k == "death":
            df = pd.DataFrame(
                {
                    id_col: stays,
                    "hospitaldischargeoffset": 3600.0,
                    "death": [i % 4 == 0 for i in range(40)],
                }
            )
            return {"death": ICUTable(df, [id_col], "hospitaldischargeoffset", "death")}
        if k == "crea":
            df = pd.DataFrame({id_col: stays, "labresultoffset": 12.0, "crea": 1.1})
            return {"crea": ICUTable(df, [id_col], "labresultoffset", "crea")}
        val = 3.0 if k == "los_icu" else 60.0
        return {k: ICUTable(pd.DataFrame({id_col: stays, k: val}), [id_col], None, k)}

    monkeypatch.setattr(tools_data.api, "load_concepts", _load)
    args = {"name": "synth_eicu", "concepts": [{"key": "age"}], "outcomes": ["death"]}
    if landmark_hours is not None:
        args["landmark_hours"] = landmark_hours
    res = dispatch("pe_data_build_table", args, ctx)
    assert (
        res["status"] == "ok" and res["data"]["columns"]["death"]["non_missing"] == 40
    )
    bad = dispatch(
        "pe_data_build_table",
        {"name": "bad", "concepts": [{"key": "crea"}], "outcomes": ["death"]},
        ctx,
    )
    assert bad["status"] == "error" and bad["error_code"] == "pe_column_unavailable"


def test_stay_outcome_with_duplicate_stay_rows_still_requires_window(
    tmp_path, monkeypatch
):
    ctx, stays = _ctx(tmp_path), list(range(101, 121))
    id_col = "patientunitstayid"
    monkeypatch.setattr(
        tools_data,
        "verified_public_demo_raw",
        lambda _: SimpleNamespace(database="eicu"),
    )
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: (stays, {}))
    monkeypatch.setattr(tools_data.api, "get_id_col_for_database", lambda _: id_col)
    dup = pd.DataFrame(
        {id_col: stays + stays[:2], "hospitaldischargeoffset": 3600.0, "death": False}
    )
    tbl = {"death": ICUTable(dup, [id_col], "hospitaldischargeoffset", "death")}
    monkeypatch.setattr(tools_data.api, "load_concepts", lambda *a, **kw: tbl)
    res = dispatch(
        "pe_data_build_table",
        {"name": "dup", "concepts": [], "outcomes": ["death"]},
        ctx,
    )
    assert res["status"] == "error" and res["error_code"] == "pe_column_unavailable"


def test_estimable_clinical_tail_cohort_not_flagged_as_separated(tmp_path):
    rng, n = np.random.default_rng(123), 1500
    age = rng.normal(65, 14, n).clip(18, 90)
    sofa = rng.integers(0, 19, n).astype(float)
    lact = rng.lognormal(0.6, 0.85, n).clip(0.5, 30.0)
    apache = rng.normal(65, 28, n).clip(5, 200)
    lact[:5], apache[:5], sofa[:5] = (
        [18, 20, 22, 24, 26],
        [165, 175, 180, 185, 190],
        [16, 17, 18, 18, 18],
    )
    vaso = rng.binomial(1, expit(-2.5 + 0.25 * sofa), n).astype(float)
    eta = -6.0 + 0.5 * vaso + 0.03 * age + 0.2 * sofa + 0.45 * lact + 0.04 * apache
    death = rng.binomial(1, expit(eta), n)
    covs = ["vaso", "age", "sofa", "lact", "apache"]
    df = pd.DataFrame(
        {
            "vaso": vaso,
            "age": age,
            "sofa": sofa,
            "lact": lact,
            "apache": apache,
            "death": death,
        }
    )

    fit = fit_estimator(
        cohort=None, X=df[covs], y=df["death"], kind="logistic", term="vaso"
    )
    assert (
        fit.converged and not fit.separation_detected and fit.point_estimate is not None
    )

    ctx = _ctx(tmp_path)
    df.to_parquet(ctx.workspace / "tables/cohort.parquet", index=False)
    model = {"outcome": "death", "covariates": covs}
    res = dispatch(
        "pe_methods_logistic",
        {"table_path": "tables/cohort.parquet", "model": model},
        ctx,
    )
    assert res["status"] == "ok", res

    comp = pd.Series(
        rng.binomial(
            1, expit(4.0 - 0.02 * age - 0.45 * lact - 0.04 * apache), n
        ).astype(bool)
    )
    terms = [
        ModelTermSpec(
            name=c, role="covariate", coding="continuous", transform="identity"
        )
        for c in ("age", "lact", "apache")
    ]
    assert (
        compute_selection_ipw(df, complete_mask=comp, selection_terms=terms)[1][
            "effective_sample_size"
        ]
        > 10
    )

    sep = df.assign(rare_arm=(np.arange(n) < 40).astype(float))
    sep.loc[sep["rare_arm"] == 1.0, "death"] = 1
    assert fit_estimator(
        cohort=None,
        X=sep[["rare_arm", "age"]],
        y=sep["death"],
        kind="logistic",
        term="rare_arm",
    ).separation_detected
    sep.to_parquet(ctx.workspace / "tables/sep.parquet", index=False)
    sep_res = dispatch(
        "pe_methods_logistic",
        {
            "table_path": "tables/sep.parquet",
            "model": {"outcome": "death", "covariates": ["rare_arm", "age"]},
        },
        ctx,
    )
    assert sep_res["status"] == "error" and sep_res["error_code"] == "method_failed"
