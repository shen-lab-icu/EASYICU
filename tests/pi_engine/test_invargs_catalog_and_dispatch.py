"""Catalog schema exposure and first-call dispatch for freeze and manuscript tools."""

from easyicu.pi_engine import discovery_safeguards, registry, tools_results
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.research_agent.reporting.pdf_render import PDFRenderResult
from tests.support.pi_plan_locks import with_plan_authority

_SECS = "title abstract introduction methods results discussion limitations".split()
_EST = "population_summary contrast measure intercurrent".split()
_CFG = EngineConfig(engine="pi")


def test_catalog_exposes_required_nested_fields():
    rows = {r["name"]: r["parameters"] for r in registry.catalog(_CFG)}
    wm, sf = rows["pe_results_write_manuscript"], rows["pe_spec_freeze"]
    sp = sf["properties"]
    ep, sv = sp["endpoints"]["items"], sp["sensitivity_variants"]["items"]
    assert wm["required"] == ["sections"] and len(sf["required"]) == 6
    assert wm["properties"]["sections"]["required"] == _SECS
    assert sp["outcome"]["required"] == sp["exposure"]["required"] == ["key"]
    assert sp["covariates"]["items"]["required"] == ["key"]
    assert sp["method"]["required"] == ["tool", "arguments"]
    assert "pattern" in sp["method"]["properties"]["tool"]
    assert sp["estimand"]["required"] == _EST
    assert sp["index_time"]["required"] == ["anchor"]
    assert "landmark" in sp["index_time"]["properties"]["anchor"]["enum"]
    assert ep["required"] == "id priority kind outcome measure".split()
    assert "OR" in ep["properties"]["measure"]["enum"]
    assert sv["required"] == ["id", "axis", "change"]
    assert "timing" in sv["properties"]["axis"]["enum"]
    assert sp["negative_control"]["required"] == ["outcome", "rationale"]
    assert ep["properties"]["outcome"]["required"] == ["key"]
    assert sp["negative_control"]["properties"]["outcome"]["required"] == ["key"]


def test_documented_first_call_shapes_dispatch(tmp_path, monkeypatch):
    ctx = with_plan_authority(ToolContext("s", "r", tmp_path, {"database": "miiv"}, _CFG, tmp_path / "g"))
    monkeypatch.setattr(discovery_safeguards, "_registered", lambda *_: True)
    d, mod = registry.dispatch, {"outcome": "o", "covariates": ["e", "c"]}
    args = {"table_path": "tables/t.parquet", "model": mod}
    ep = {"id": "p1", "priority": "primary", "kind": "effect", "measure": "OR"}
    spec = dict(idea_id="cp2", discovery_db="miiv", population={"adult": True})
    spec |= dict(exposure={"key": "e"}, outcome={"key": "o"}, kind="confirmatory")
    spec |= dict(covariates=[{"key": "c"}], estimand=dict.fromkeys(_EST, "x"))
    spec |= dict(method={"tool": "pe_methods_logistic", "arguments": args})
    spec |= dict(index_time={"anchor": "landmark", "landmark_hours": 24})
    spec |= dict(endpoints=[ep | {"outcome": {"key": "o"}}])
    spec |= dict(sensitivity_variants=[{"id": "s1", "axis": "timing", "change": "a"}])
    assert d("pe_spec_freeze", spec, ctx)["status"] == "ok"
    compact = spec | {"covariates": ["c"]}
    assert d("pe_spec_freeze", compact, ctx)["status"] == "ok"
    bad = d("pe_spec_freeze", spec | {"covariates": [None]}, ctx)
    assert bad["error_code"] == "pe_invalid_arguments"
    assert any("covariates[]" in m for m in bad["data"]["invalid_fields"])
    assert d("pe_results_record", {"question": "Q", "database": "m"}, ctx)["status"]
    monkeypatch.setattr(tools_results, "render_pdf_for_run", _pdf)
    secs = dict.fromkeys(_SECS, "Text.") | {"conclusions": "Takeaway."}
    assert d("pe_results_write_manuscript", {"sections": secs}, ctx)["status"] == "ok"
    assert "Takeaway." in (tmp_path / "manuscript/manuscript.md").read_text("utf-8")
    dup = d(
        "pe_results_write_manuscript", {"sections": secs | {"conclusion": "X"}}, ctx
    )
    assert dup["error_code"] == "pe_invalid_arguments"


def _pdf(**kw):
    (p := kw["tex_path"].with_suffix(".pdf")).write_bytes(b"%PDF-1.4\n")
    return PDFRenderResult(p, None, None, "stub", True, [])
