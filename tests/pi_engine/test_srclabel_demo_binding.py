from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from easyicu.pi_engine import tools_data, tools_results, validators_w2
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import gateway_pi
import launch_pi


def context(tmp_path, binding):
    return ToolContext("test", "test", tmp_path, {"database": "miiv", "format": "csv.gz", "binding": binding, "release": "test-release", "source_id": "synthetic-source"}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")


@pytest.mark.parametrize("binding, database, scope", [("public_demo", "miiv_demo", "demo"), ("synthetic", "miiv_demo", "synthetic"), ("evaluator_snapshot", "miiv", "full")])
def test_model_source_and_validator(tmp_path, binding, database, scope):
    ctx = context(tmp_path, binding)
    source = tools_data._sources(tools_data.EmptyParams(), ctx).data["bound_source"]
    assert source["database"] == database and scope in source["label"].lower()
    assert source["binding"] == binding and source["release"] == "test-release" and source["source_id"] == "synthetic-source"
    assert tools_data._outcomes(tools_data.EmptyParams(), ctx).data["database"] == database
    assert tools_data._search(tools_data.SearchParams(query="sofa"), ctx).data["database"] == database
    assert tools_data._get(tools_data.GetParams(key="sofa"), ctx).data["database"] == database
    doc = ResultsDocument(question="Synthetic", database="miiv_demo", definitions=[], cohort_flow=[], estimates=[])
    findings = list(validators_w2._source(doc, validators_w2._SourceParams(), ctx))
    assert bool(findings) == (binding == "evaluator_snapshot")
    if binding == "public_demo":
        doc.database = "MIMIC-IV Demo"
        assert not list(validators_w2._source(doc, validators_w2._SourceParams(), ctx))


def test_staged_binding_and_identity(tmp_path):
    stage = {"db": "miiv", "raw_directory": "synthetic", "source_id": "synthetic_demo", "source_version": "synthetic"}
    source = gateway_pi.bound_source(tmp_path, stage)
    assert source["binding"] == "synthetic" and source["release"] == "synthetic" and source["source_id"] == "synthetic_demo"
    identity = launch_pi.engine_identity(source=source)["source_binding"]
    assert identity["kind"] == "synthetic" and identity["release"] == "synthetic" and identity["source_id"] == "synthetic_demo"


@pytest.mark.parametrize("binding, scope", [("public_demo", "demo"), ("evaluator_snapshot", "full")])
def test_manuscript_source(tmp_path, monkeypatch, binding, scope):
    ctx = context(tmp_path, binding)
    doc = ResultsDocument(question="Synthetic", database="miiv", definitions=[], cohort_flow=[], estimates=[])
    monkeypatch.setattr(tools_results, "_read_results", lambda _: doc)
    seen = {}
    def latex(**kwargs):
        seen.update(kwargs)
        return "synthetic"
    def pdf(*, tex_path):
        path = tex_path.with_suffix(".pdf")
        path.write_bytes(b"%PDF synthetic")
        return SimpleNamespace(success=True, pdf_path=path)
    monkeypatch.setattr(tools_results, "scaffold_to_latex", latex)
    monkeypatch.setattr(tools_results, "render_pdf_for_run", pdf)
    sections = dict.fromkeys(("title", "abstract", "introduction", "methods", "results", "discussion", "limitations", "conclusion"), "Synthetic prose")
    result = tools_results._write_manuscript(tools_results.WriteManuscriptParams(sections=sections), ctx)
    assert result.status == "ok"
    text = (tmp_path / "manuscript/manuscript.md").read_text().lower()
    assert scope in text.split("## methods", 1)[1].split("## results", 1)[0]
    assert scope in text.split("## limitations", 1)[1].split("## conclusion", 1)[0]
    assert scope in seen["source_database"].lower()
