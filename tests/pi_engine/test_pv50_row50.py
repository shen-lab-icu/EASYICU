import json
from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace


def _check(tmp, exp, covs, parts=(), *, variants=None):
    ctx = EngineWorkspace(tmp, "p", "s").create_run(
        "s", "r", {}, EngineConfig(engine="pi")
    )
    ds = [{"key": exp, "role": "exposure"}]
    ds += [{"key": k, "role": "covariate"} for k in covs]
    for definition in ds:
        if definition["key"] in (variants or {}):
            definition["variant"] = variants[definition["key"]]
    ds.append({"key": "mort", "role": "outcome"})
    d = {"question": "q", "database": "demo", "cohort_flow": [{"step": "a", "n": 40}]}
    d |= {"definitions": ds, "estimates": []}
    (ctx.workspace / "results/result_tables.json").write_text(json.dumps(d))
    w = {"origin": "icu", "start_hours": -24, "end_hours": 0}
    mw = {"origin": "icu", "start_hours": 1, "end_hours": 24}
    cs = [{"key": k, "role": "baseline", "window": w} for k in covs]
    a = {"time_zero": "icu", "windows": {"mort": mw}, "covariates": cs}
    a["exposure_components"] = list(parts)
    return dispatch("pe_validators_adjustment", a, ctx)


def test_row50_overadjustment_caution_and_negatives(tmp_path):
    r = _check(tmp_path / "a", "sofa", ["crea", "age"])
    assert (r["status"], r["guard"]) == ("ok", "passed")
    assert [f["code"] for f in r["data"]["findings"]] == [
        "exposure_component_adjustment"
    ]
    c = _check(tmp_path / "b", "sirs", ["age"])
    assert [f["code"] for f in c["data"]["findings"]] == [
        "composite_exposure_unverified"
    ]
    assert "compare them with the adjustment terms" in c["data"]["findings"][0]["fix_hint"]
    assert (
        _check(tmp_path / "c", "sofa", ["age", "sofa_mean"])["data"]["findings"] == []
    )
    assert _check(tmp_path / "d", "sirs", ["age"], ["temp"])["data"]["findings"] == []

    assert not _check(tmp_path / "e", "lactate", ["age"])["data"]["findings"]
    assert not _check(tmp_path / "f", "sirs", [])["data"]["findings"]


def test_row50_covariate_definition_variant(tmp_path):
    result = _check(tmp_path, "sofa", ["marker"], variants={"marker": "crea@v1"})
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert [(f["code"], f["location"]) for f in result["data"]["findings"]] == [
        ("exposure_component_adjustment", "results/result_tables.json#/definitions/1")
    ]
