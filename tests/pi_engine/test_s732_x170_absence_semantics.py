"""Regression tests for X170 cross-source absence-semantics mismatch."""

from copy import deepcopy
from pydantic import ValidationError
import pytest
from test_im2_safeguards import _spec, engine, xr_engine  # noqa: F401
from easyicu.pi_engine import receipts, registry
from easyicu.pi_engine.builder_definitions import definition_record
from easyicu.pi_engine.replication_absence import check_absence_semantics
from easyicu.pi_engine.replication_artifacts import _DatabaseResult, _Effect

_W, _POP = {"start_hours": 0.0, "end_hours": 24.0}, {"adult": True}
_POS = ("positive_only_event", "assessable_negative")
_MIS = ("missing_is_unknown", "as_recorded")
_EXP = ("explicit_negative", "as_recorded")
_TAG, _UNAV = "absence_semantics_mismatch", "evidence_unavailable"


def _r(k, sem, pol=None):
    own = {"absence": pol} if pol is not None else {}
    return definition_record(
        k, _POP, window=_W, aggregation="max", semantics=sem, owner=own
    )


def _v(sem, pol=None, **kw):
    return {"definitions": [_r("vaso_ind", sem, pol)], **kw}


def _run(env, monkeypatch, p_defs, t_defs, *, freeze=False):
    (ctx, _), (a, b) = env
    col = {"key": "vaso_ind", "window": _W, "aggregation": "max"}
    spec = _spec("abs_idea") | {"discovery_db": a, "exposure": col}
    spec["method"]["arguments"]["model"]["covariates"] = ["vaso_ind"]
    bind, fitted = {}, []
    if freeze:
        fr = registry.dispatch("pe_spec_freeze", spec, ctx)
        bind = {"idea_id": spec["idea_id"], "spec_hash": fr["data"]["sha256"]}

    def patched(tool, args, target, orig=registry.dispatch):
        if tool == spec["method"]["tool"] and target.workspace != ctx.workspace:
            fitted.append(target.source["database"])
        res = orig(tool, args, target)
        if tool == "pe_data_build_table" and res["status"] == "ok":
            res["data"].pop("definitions", None)
            res["data"].pop("absence_semantics", None)
            src = p_defs if target.workspace == ctx.workspace else t_defs
            res["data"].update(deepcopy(src))
        return res

    monkeypatch.setattr(registry, "dispatch", patched)
    bld = {"name": "abs_idea", "population": _POP, "concepts": [col, spec["outcome"]]}
    assert receipts.dispatch_recorded("pe_data_build_table", bld, ctx)["status"] == "ok"
    m_args = spec["method"]["arguments"] | bind
    fit = receipts.dispatch_recorded(spec["method"]["tool"], m_args, ctx)
    req = {"estimate_ref": fit["data"]["estimates"][0]["id"], "databases": [b]}
    out = registry.dispatch("pe_replicate_across_dbs", req, ctx)
    assert (out["status"], out["guard"]) == ("ok", "passed")
    return out["data"], fitted


@pytest.mark.parametrize("freeze", [False, True])
def test_mismatch_and_matching(xr_engine, monkeypatch, freeze):  # noqa: F811
    dst = xr_engine[1][1]
    pol_only = (_POS[0], "as_recorded")
    for p, t in ((_POS, _MIS), (_MIS, _POS), (_POS, pol_only), (_EXP, _MIS)):
        d, fit = _run(xr_engine, monkeypatch, _v(*p), _v(*t), freeze=freeze)
        row = d["databases"][dst]
        assert (row["status"], row["reason"]) == ("not_estimable", _TAG)
        assert row["estimate"] is None and not fit
        assert _TAG in row["definition_differences"]["vaso_ind"]
        assert d["pooled"]["databases_pooled"] == 0
    if not freeze:
        ok_r = _r("vaso_ind", " POSITIVE_ONLY_EVENT ", " assessable_negative ")
        t_ok = {"definitions": [_r("population", None), ok_r]}
        t_ok["absence_semantics"] = {"vaso_ind": _POS[0]}
        as_rec = _v(None, "as_recorded")
        for p, t in ((_v(*_POS), t_ok), (_v(*_MIS), _v(*_MIS)), (as_rec, as_rec)):
            d, fit = _run(xr_engine, monkeypatch, p, t)
            row = d["databases"][dst]
            assert (row["status"], row["reason"]) == ("replicated_estimate", None)
            assert d["pooled"]["databases_pooled"] == 2 and fit == [dst]


def test_missing_corrupt_and_schema(xr_engine, monkeypatch):  # noqa: F811
    pos, mis, dst = _v(*_POS), _v(*_MIS), xr_engine[1][1]
    nk = {"definitions": [{"key": "vaso_ind", "absence": "assessable_negative"}]}
    nl = {"definitions": [{"key": "vaso_ind", "absence_semantics": None}]}
    empty = {"definitions": []}
    for p, t in (({}, pos), (pos, {}), ({}, {}), (pos, empty)):
        d, fit = _run(xr_engine, monkeypatch, p, t)
        row = d["databases"][dst]
        assert (row["status"], row["reason"]) == ("not_estimable", _UNAV)
        assert row["estimate"] is None and not fit
        assert d["pooled"]["databases_pooled"] == 0
    for p, t in ((pos, nk), (_v(_POS[0]), pos), (pos, nl)):
        d, fit = _run(xr_engine, monkeypatch, p, t)
        assert d["databases"][dst]["reason"] == _UNAV and not fit
    bad = [None, "x", {"definitions": "x"}, {"absence_semantics": "x"}]
    bad += [{"definitions": [{"key": "vaso_ind", "absence_semantics": " "}]}]
    bad += [{"definitions": [{"key": "vaso_ind", "absence_semantics": True}]}]
    bad += [{"definitions": [_r("vaso_ind", *_MIS)] * 2}]
    bad.append(_v(*_MIS, absence_semantics={"vaso_ind": _POS[0]}))
    assert all(check_absence_semantics(mis, b, {})["reason"] == _UNAV for b in bad)
    e = _Effect(n=30, estimate=1.4, ci_low=1.1, ci_high=1.8, measure="OR").model_dump()
    r1 = e | {"status": "replicated_estimate", "definition_differences": {"v": [_TAG]}}
    r2 = e | {"status": "replicated_estimate", "reason": _UNAV}
    for kw in (r1, r2, {"status": "not_estimable", "reason": "untyped"}):
        with pytest.raises(ValidationError):
            _DatabaseResult(**kw)
    assert _DatabaseResult(status="not_estimable", reason=_UNAV).reason == _UNAV
