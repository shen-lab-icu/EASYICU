import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from easyicu.pi_engine import (
    tools_data as data,
    tools_results as results,
    validators_w2 as validators,
)
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import gateway_pi as gateway
import launch_pi as launch


def context(path, binding):
    source = dict(database="miiv", format="csv.gz", binding=binding)
    source.update(release="test-release", source_id="synthetic-source")
    return ToolContext(
        "test", "test", path, source, EngineConfig(engine="pi"), path / "guard"
    )


def document(database):
    return ResultsDocument(
        question="Synthetic",
        database=database,
        definitions=[],
        cohort_flow=[],
        estimates=[],
    )


@pytest.mark.parametrize(
    "binding,db,scope",
    [
        ("public_demo", "miiv_demo", "demo"),
        ("synthetic", "miiv_demo", "synthetic"),
        ("evaluator_snapshot", "miiv", "full"),
    ],
)
def test_model_source_and_validator(tmp_path, monkeypatch, binding, db, scope):
    ctx = context(tmp_path, binding)
    monkeypatch.setattr(data, "registered_definition", lambda _: SimpleNamespace())
    monkeypatch.setattr(data, "_definition_row", lambda *_: {})
    monkeypatch.setattr(data, "_variants", lambda _: [])
    source = data._sources(data.EmptyParams(), ctx).data["bound_source"]
    assert source == dict(
        database=db,
        format="csv.gz",
        label=source["label"],
        binding=binding,
        release="test-release",
        source_id="synthetic-source",
    )
    assert scope in source["label"].lower()
    for call in (
        data._outcomes(data.EmptyParams(), ctx),
        data._search(data.SearchParams(query="synthetic_concept"), ctx),
        data._get(data.GetParams(key="synthetic_concept"), ctx),
    ):
        assert call.data["database"] == db
    for name in ("miiv_demo", "MIMIC-IV Demo"):
        findings = validators._source(document(name), validators._SourceParams(), ctx)
        assert bool(list(findings)) == (binding == "evaluator_snapshot")


def test_staged_binding_and_identity(tmp_path):
    stage = dict(
        db="miiv",
        raw_directory="synthetic",
        source_id="synthetic_demo",
        source_version="synthetic",
    )
    source = gateway.bound_source(tmp_path, stage)
    assert (source["binding"], source["release"], source["source_id"]) == (
        "synthetic",
        "synthetic",
        "synthetic_demo",
    )
    identity = launch.engine_identity(source=source)["source_binding"]
    assert (identity["kind"], identity["release"], identity["source_id"]) == (
        "synthetic",
        "synthetic",
        "synthetic_demo",
    )


def test_full_binding_rejects_demo_label(tmp_path):
    ctx = context(tmp_path, "evaluator_snapshot")
    ctx.source["label"] = "miiv_demo"
    findings = validators._source(
        document("MIMIC-IV Demo"), validators._SourceParams(), ctx
    )
    assert list(findings)


@pytest.mark.parametrize(
    "binding,scope", [("public_demo", "demo"), ("evaluator_snapshot", "full")]
)
def test_manuscript_source(tmp_path, monkeypatch, binding, scope):
    ctx = context(tmp_path, binding)
    monkeypatch.setattr(results, "_read_results", lambda _: document("miiv"))
    seen = {}

    def latex(**kwargs):
        seen.update(kwargs)
        return "synthetic"

    def pdf(*, tex_path):
        path = tex_path.with_suffix(".pdf")
        path.write_bytes(b"%PDF synthetic")
        return SimpleNamespace(success=True, pdf_path=path)

    monkeypatch.setattr(results, "scaffold_to_latex", latex)
    monkeypatch.setattr(results, "render_pdf_for_run", pdf)
    sections = dict.fromkeys(
        "title abstract introduction methods results discussion limitations conclusion".split(),
        "Synthetic prose",
    )
    result = results._write_manuscript(
        results.WriteManuscriptParams(sections=sections), ctx
    )
    assert result.status == "ok"
    text = (tmp_path / "manuscript/manuscript.md").read_text().lower()
    for start, end in (("methods", "results"), ("limitations", "conclusion")):
        assert scope in text.split("## " + start, 1)[1].split("## " + end, 1)[0]
    assert scope in seen["source_database"].lower()


def test_synthetic_de1_end_to_end(tmp_path):
    run = tmp_path / "run"
    script = Path(__file__).resolve().parents[2] / "tools/pi_engine/run_engine_pi.sh"
    result = subprocess.run(
        [str(script), "DE1", str(run), "--stub", "--synthetic"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    for path in ("work/engine_identity.json", "work/receipts/run_receipt.json"):
        record = json.loads((run / path).read_text())
        identity = record.get("engine_identity", record)["source_binding"]
        assert (
            identity["kind"] == "synthetic"
            and identity["source_id"] == "synthetic_demo"
        )
    text = (run / "work/manuscript/manuscript.md").read_text().lower()
    for start, end in (("methods", "results"), ("limitations", "conclusion")):
        assert "demo" in text.split("## " + start, 1)[1].split("## " + end, 1)[0]
