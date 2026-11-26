from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import builder_definitions as bd, receipts, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.scores import icu_mortality
from easyicu.table import ICUTable

_WF, _CU, _PI = "pe_window_fallback", "pe_column_unavailable", "pe_pre_icu_undeclared"
_PU, _ND, _AGE = "pe_population_unavailable", "pe_pre_icu_no_data", [{"key": "age"}]
_SKEY = {"sep3", "sep3_sofa1", "sep3_sofa2", "susp_inf", "vent_ind"}
_EVIDENCE = {"sofa", "sofa2", "abx", "samp", "vent_ind"}
_PRE = [("sep3", -24, 24, 24), ("sep3_sofa2", -12, 12, 24), ("susp_inf", -24, 0, None)]


def _c(k="lact", s=0, e=24, **kw):
    w = {"start_hours": s, "end_hours": e, **kw}
    return {"key": k, "window": w, "aggregation": "max"}


def _cr(k="sep3", s=0, e=24, **kw):
    w = {"start_hours": s, "end_hours": e, **kw}
    d = {"action": "include", "key": k, "missing_policy": "complete_case"}
    return {**d, "window": w}


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    ids = pd.RangeIndex(40, name="stay_id")
    los = pd.Series(3.0, index=ids)
    death = pd.Series(ids % 2 == 0, index=ids, dtype="boolean")
    dtime = pd.Series(60.0, index=ids).where(death)
    st, cfg = {"fail": set(), "pre_n": 4, "n": {}}, EngineConfig(engine="pi")
    src = {"database": "miiv", "path": str(tmp_path)}
    ctx = ToolContext("s", "r", tmp_path, src, cfg, tmp_path / "g")
    demo = SimpleNamespace(database="miiv")
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _: demo)
    flow = (ids.to_list(), {"source_icu_stays": {"n": 40}})
    monkeypatch.setattr(tools_data, "_select_stays", lambda *_: flow)

    def load(keys, **kw):
        sel, out = kw["patient_ids"]["stay_id"], {}
        for k in [keys] if isinstance(keys, str) else list(keys):
            st["n"][k] = st["n"].get(k, 0) + 1
            if k in st["fail"] or f"{k}:{st['n'][k]}" in st["fail"]:
                raise RuntimeError(k)
            if k in {"los_icu", "icu_death"}:
                s = los if k == "los_icu" else death
                out[k] = s.loc[sel].rename(k).reset_index()
            elif k == "age":
                out[k] = pd.DataFrame({"stay_id": sel, "age": 60.0})
            else:
                sub = [i for i in sel if i < 34] if k in _SKEY else sel
                t = [-6.0 if k in _EVIDENCE and i < st["pre_n"] else 6.0 for i in sub]
                v = True if k in _SKEY | _EVIDENCE else np.linspace(1, 4, len(sel))
                df = pd.DataFrame({"stay_id": sub, "t": t, k: v})
                out[k] = ICUTable(df, id_columns=["stay_id"], index_column="t")
        return out

    def deaths(*_, patient_ids):
        d = pd.DataFrame({"icu_death": death, "icu_death_time_hours": dtime})
        f = d.loc[patient_ids["stay_id"]].reset_index()
        f.attrs["event_time_kind"] = "recorded"
        return f

    monkeypatch.setattr(tools_data.api, "load_concepts", load)
    monkeypatch.setattr(icu_mortality, "load_icu_death", deaths)

    def go(name, concepts=None, criteria=None, lm=None, fail=None, **pop):
        st["n"].clear()
        if fail:
            st["fail"].add(fail)
        req = {"name": name, "concepts": concepts or [_c()], "outcomes": ["icu_death"]}
        req["population"] = {"criteria": criteria or [], **pop}
        if lm is not None:
            req["landmark_hours"] = lm
        res = receipts.dispatch_recorded("pe_data_build_table", req, ctx)
        st["fail"].clear()
        return res

    return ctx, st, go


def test_scope_recovery_and_collision(synthetic):
    _, _, go = synthetic
    assert go("a", [_c("crea"), _c()], fail="lact")["error_code"] == _CU
    assert go("b", [_c("lact", 0, 12)])["error_code"] == _WF
    assert go("c", [_c("crea", 0, 12)])["status"] == "ok"
    assert go("d", [_c("lact", 0, 12)], adult=True)["status"] == "ok"
    assert go("e", [_c("lact", 0.0, 24.0)])["status"] == "ok"
    assert go("s48", [_c("lact", 0, 48)])["status"] == "ok"
    cs, cr = [_c("sep3", 0, 12), _c()], [_cr("sep3", 0, 24)]
    assert go("m1", cs, cr, lm=24, fail="lact")["error_code"] == _CU
    assert go("m2", cs, cr, lm=24)["status"] == "ok"
    assert go("m3", cs, cr, lm=24, fail="sep3:2")["error_code"] == _CU
    assert go("m4", cs, cr, lm=24)["status"] == "ok"
    dup = [_cr("sep3", 0, 12), _cr("sep3", 12, 24)]
    assert go("d1", _AGE, dup, lm=24, fail="sep3:2")["error_code"] == _PU
    bad = [dup[0], _cr("sep3", 12, 18)]
    assert go("d2", _AGE, bad, lm=24)["error_code"] == _WF
    assert go("d3", _AGE, dup, lm=24)["status"] == "ok"


def test_effective_window_clip_removal_and_initial(synthetic):
    _, _, go = synthetic
    assert go("v1", [_c("vent_ind", -12, 12)], fail="vent_ind")["error_code"] == _CU
    for clip in ({"start": "icu_admission"}, {"end": "none"}):
        r = go("vb", [_c("vent_ind", -12, 12, clip=clip)])
        assert r["error_code"] == _WF and r["guard"] == "passed"
    assert go("vr", [{"key": "vent_ind"}])["error_code"] == _WF
    assert go("vd", [_c("vent_ind", -12, 12, clip={"start": "none"})])["status"] == "ok"
    assert go("a1", [_c("age", 0, 24)], fail="age")["error_code"] == _CU
    assert go("a2", _AGE)["error_code"] == _WF
    assert go("u1", [{"key": "lact"}])["error_code"] == _CU
    assert go("u2", [_c("lact", 0, 24)])["status"] == "ok"


@pytest.mark.parametrize("k,s,e,lm", _PRE)
def test_pre_icu_undeclared_refused(synthetic, k, s, e, lm):
    _, _, go = synthetic
    r = go("p0", _AGE, [_cr(k, s, e)], lm=lm)
    assert r["error_code"] == _PI and r["guard"] == "passed"
    assert "window.pre_icu" in r["summary"] and "deviation" not in r["summary"].lower()


@pytest.mark.parametrize("pre_n,exp_n,exp_p", [(4, "<10", "<10"), (20, 20, 0.5)])
def test_pre_icu_declared_coverage_and_zero(synthetic, pre_n, exp_n, exp_p):
    ctx, st, go = synthetic
    st["pre_n"] = pre_n
    cr = [_cr("sep3", -24, 24, pre_icu="sepsis3_standard")]
    r = go("p1", _AGE, cr, lm=24)
    assert r["status"] == "ok" and r["guard"] == "passed"
    b = receipts.read_analysis(ctx)["builder_definitions"]
    pop = b[-1]["definitions"][0]["population_rules"]
    info = pop["criteria"]["criterion_1"]["pre_icu_info"]
    assert info["pre_icu_coverage"] == "partial" and info["pre_icu_proportion"] == exp_p
    assert info["coverage_counts"]["pre_icu_n"] == exp_n
    assert info["assumption"] == "baseline_sofa_cummin"
    txt = bd.render_cohort(b) + bd.render_definitions(b)
    assert "includes pre-ICU evidence (sepsis3_standard)" in txt and "partial" in txt
    assert "baseline_sofa_cummin" in txt and "sensitivity" in txt
    st["pre_n"] = 0
    z = go("p0z", _AGE, cr, lm=24)
    assert z["error_code"] == _ND and z["guard"] == "passed"
    assert "within-ICU" in z["summary"]


def test_non_pre_icu_and_schema(synthetic):
    ctx, _, go = synthetic
    assert "pre_icu" in tools_data.Window.model_json_schema()["properties"]
    for cls in (tools_data.CohortCriterion, tools_data.ConceptColumn):
        assert "deviation" not in cls.model_json_schema()["properties"]
    with pytest.raises(ValidationError):
        tools_data.CohortCriterion(**_cr("sep3", 0, 24), deviation="x")
    assert go("icu", _AGE, [_cr("sep3", 0, 24)], lm=24)["status"] == "ok"
    assert go("vent", _AGE, [_cr("vent_ind", -24, 0)])["status"] == "ok"
    j = receipts.read_analysis(ctx)
    c1 = j["builder_definitions"][0]["definitions"][0]["population_rules"]["criteria"]
    assert "failed_builds" not in j and "pre_icu_info" not in c1["criterion_1"]
