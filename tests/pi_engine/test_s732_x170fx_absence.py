"""Review probes: equivalent absence labels, exact-build evidence, marked estimates."""

import pytest
from pydantic import ValidationError
from test_im2_safeguards import _spec, engine, xr_engine  # noqa: F401
from test_s732_x170_absence_semantics import _TAG, _UNAV, _definitions

from easyicu.pi_engine import receipts, registry
from easyicu.pi_engine.replication_absence import absence_issue
from easyicu.pi_engine.replication_artifacts import _DatabaseResult, _Effect
from easyicu.pi_engine.tools_replication import definition_digests, diff_definitions

_POS, _MIS, _EXP = "positive_only_event", "missing_is_unknown", "explicit_negative"


def _run(env, monkeypatch, builds, target, freeze):
    (ctx, _), (a, b) = env
    spec = _spec("absence") | {"discovery_db": a, "exposure": {"key": "vaso_ind"}}
    tool, args = spec["method"]["tool"], spec["method"]["arguments"]
    args["model"]["covariates"] = ["vaso_ind"]
    if freeze:
        digest = registry.dispatch("pe_spec_freeze", spec, ctx)["data"]["sha256"]
        args = args | dict(idea_id="absence", spec_hash=digest)
    fitted, queue = [], list(builds)

    def dispatch(name, args, owner, original=registry.dispatch):
        independent = owner.workspace != ctx.workspace
        if name == tool and independent:
            fitted.append(owner.source["database"])
        result = original(name, args, owner)
        if name == "pe_data_build_table" and result["status"] == "ok":
            rows = target if independent else queue.pop(0)
            result["data"].pop("definitions")
            result["data"].update({} if rows is None else {"definitions": rows})
        return result

    monkeypatch.setattr(registry, "dispatch", dispatch)
    cols = [spec["exposure"], spec["outcome"]]
    build = dict(name="absence", population=spec["population"], concepts=cols)
    for _ in builds:
        assert (
            receipts.dispatch_recorded("pe_data_build_table", build, ctx)["status"]
            == "ok"
        )
    fit = receipts.dispatch_recorded(tool, args, ctx)
    req = dict(estimate_ref=fit["data"]["estimates"][0]["id"], databases=[b])
    result = registry.dispatch("pe_replicate_across_dbs", req, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    return result["data"]["databases"][b], fitted


@pytest.mark.parametrize("freeze", [False, True])
def test_equivalent_labels_replicate(xr_engine, monkeypatch, freeze):  # noqa: F811
    primary = _definitions(_POS, "as_recorded")
    target = _definitions(_MIS, "as_recorded")
    row, fitted = _run(xr_engine, monkeypatch, [primary], target, freeze)
    assert (row["status"], row["reason"]) == ("replicated_estimate", None)
    assert fitted == [xr_engine[1][1]]
    assert all(_TAG not in v for v in row["definition_differences"].values())
    assert row["definition_differences"] == {}


@pytest.mark.parametrize("freeze", [False, True])
def test_rebuild_without_definitions_has_no_evidence(xr_engine, monkeypatch, freeze):  # noqa: F811
    rows = _definitions(_POS, "assessable_negative")
    row, fitted = _run(xr_engine, monkeypatch, [rows, None], rows, freeze)
    assert (row["status"], row["reason"]) == ("not_estimable", _UNAV)
    assert row["estimate"] is None and not fitted


def test_effective_absence_coding():
    def issue(left, right):
        wrap = lambda pair: {"definitions": _definitions(*pair)}  # noqa: E731
        return absence_issue(wrap(left), wrap(right), ["vaso_ind"]).get("reason")

    rec, neg = "as_recorded", "assessable_negative"
    assert issue((_POS, rec), (_MIS, rec)) is None
    assert issue((_POS, neg), (_MIS, neg)) == _TAG
    assert issue((_EXP, rec), (_POS, rec)) == _TAG
    assert issue((_POS, neg), (_POS, rec)) == _TAG
    left, right = ({"definitions": _definitions(k, rec)} for k in (_POS, _MIS))
    digest = [definition_digests(d, cross_db=True)["vaso_ind"] for d in (left, right)]
    assert digest[0]["absence_semantics"] == digest[1]["absence_semantics"]
    assert digest[0]["definitions"] == digest[1]["definitions"]
    assert _TAG in diff_definitions(definition_digests(left), right)["vaso_ind"]


def test_estimate_cannot_carry_absence_marker():
    effect = _Effect(
        n=30, estimate=1.4, ci_low=1.1, ci_high=1.8, measure="OR"
    ).model_dump()
    with pytest.raises(ValidationError):
        _DatabaseResult(
            status="replicated_estimate",
            **effect,
            definition_differences={"vaso_ind": ["units_mismatch", _TAG]},
        )
    _DatabaseResult(
        status="replicated_estimate",
        **effect,
        definition_differences={"vaso_ind": ["definitions_mismatch"]},
    )
