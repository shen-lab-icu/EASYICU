"""Cross-source absence evidence must be available and compatible before fitting."""

import pytest
from pydantic import ValidationError
from test_im2_safeguards import _spec, engine, xr_engine  # noqa: F401

from easyicu.pi_engine import receipts, registry
from easyicu.pi_engine.builder_definitions import definition_record
from easyicu.pi_engine.replication_absence import absence_issue
from easyicu.pi_engine.replication_artifacts import _DatabaseResult, _Effect

_POS, _MIS = (
    ("positive_only_event", "assessable_negative"),
    ("missing_is_unknown", "as_recorded"),
)
_TAG, _UNAV = "absence_semantics_mismatch", "evidence_unavailable"


def _definitions(kind, policy):
    return [
        definition_record("vaso_ind", {}, semantics=kind, owner={"absence": policy}),
        definition_record("death", {}),
    ]


def _run(env, monkeypatch, primary, target, freeze):
    (ctx, _), (a, b) = env
    spec = _spec("absence") | {"discovery_db": a, "exposure": {"key": "vaso_ind"}}
    tool, args = spec["method"]["tool"], spec["method"]["arguments"]
    args["model"]["covariates"] = ["vaso_ind"]
    if freeze:
        digest = registry.dispatch("pe_spec_freeze", spec, ctx)["data"]["sha256"]
        args = args | dict(idea_id="absence", spec_hash=digest)
    fitted = []

    def dispatch(name, args, owner, original=registry.dispatch):
        independent = owner.workspace != ctx.workspace
        if name == tool and independent:
            fitted.append(owner.source["database"])
        result = original(name, args, owner)
        if name == "pe_data_build_table" and result["status"] == "ok":
            result["data"]["definitions"] = target if independent else primary
        return result

    monkeypatch.setattr(registry, "dispatch", dispatch)
    cols = [spec["exposure"], spec["outcome"]]
    build = dict(name="absence", population=spec["population"], concepts=cols)
    receipts.dispatch_recorded("pe_data_build_table", build, ctx)
    fit = receipts.dispatch_recorded(tool, args, ctx)
    req = dict(estimate_ref=fit["data"]["estimates"][0]["id"], databases=[b])
    result = registry.dispatch("pe_replicate_across_dbs", req, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    return result["data"]["databases"][b], result["data"]["pooled"], fitted


@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("case", ["kind", "policy", "match", "missing", "partial"])
def test_replication_evidence(xr_engine, monkeypatch, freeze, case):  # noqa: F811
    variants = {"kind": _MIS, "policy": (_POS[0], _MIS[1])}
    primary, target = _definitions(*_POS), _definitions(*variants.get(case, _POS))
    if case == "missing":
        primary = []
    if case == "partial":
        primary, target = primary[:1], target[:1]
    row, pooled, fitted = _run(xr_engine, monkeypatch, primary, target[::-1], freeze)
    if case == "match":
        assert (row["status"], row["reason"]) == ("replicated_estimate", None)
        assert pooled["databases_pooled"] == 2 and fitted == [xr_engine[1][1]]
    else:
        reason = _TAG if case in variants else _UNAV
        assert (row["status"], row["reason"]) == ("not_estimable", reason)
        assert row["estimate"] is None and not fitted
        assert pooled["databases_pooled"] == 0
        if reason == _TAG:
            assert row["definition_differences"] == {"vaso_ind": [_TAG]}


def test_corrupt_absence_evidence():
    rows = _definitions(*_POS)
    primary, row = {"definitions": rows}, rows[0]
    bad = [None, {}, {"definitions": []}, {"definitions": "invalid"}]
    bad.append({"definitions": [row, *rows]})
    bad.append(primary | {"absence_semantics": {"vaso_ind": _MIS[0]}})
    for value in (" ", True, None, "unknown"):
        bad.append({"definitions": [row | {"absence_semantics": value}, rows[1]]})
    bad.append(
        {"definitions": [{k: v for k, v in row.items() if k != "absence"}, rows[1]]}
    )
    for item in bad:
        assert absence_issue(primary, item, ["vaso_ind"]) == {"reason": _UNAV}


def test_refusal_reason_cannot_accompany_an_estimate():
    effect = _Effect(n=30, estimate=1.4, ci_low=1.1, ci_high=1.8, measure="OR")
    for reason in (_TAG, _UNAV):
        with pytest.raises(ValidationError):
            _DatabaseResult(
                status="replicated_estimate", reason=reason, **effect.model_dump()
            )
