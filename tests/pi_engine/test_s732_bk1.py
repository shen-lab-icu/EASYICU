import json
import sys
from pathlib import Path

import pytest

from easyicu.pi_engine import tools_data, validators_w2
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import deliverables_bridge as bridge  # noqa: E402


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", "alpha-demo2"),
        ("label", "demo2.2"),
        ("release", "demo2.2"),
        ("label", "alpha-demov2"),
    ],
)
def test_snapshot_rejects_demo(tmp_path, field, value):
    source = {"database": "alpha", "binding": "evaluator_snapshot", field: value}
    ctx = ToolContext(
        "test", "test", tmp_path, source, EngineConfig(engine="pi"), tmp_path / "guard"
    )
    label = tools_data.bound_source_info(source)[1]
    doc = ResultsDocument(
        question="Synthetic",
        database=label,
        definitions=[],
        cohort_flow=[],
        estimates=[],
    )
    assert list(validators_w2._source(doc, validators_w2._SourceParams(), ctx))
    for release in ("3.1", "2.0", "demography"):
        ctx.source.clear()
        ctx.source.update(
            database="alpha", binding="evaluator_snapshot", release=release
        )
        doc.database = tools_data.bound_source_info(ctx.source)[1]
        assert not list(validators_w2._source(doc, validators_w2._SourceParams(), ctx))


def test_labels():
    assert tools_data.bound_source_info(
        {"database": "alpha_demo", "binding": "synthetic", "release": "synthetic"}
    ) == ("alpha_demo", "alpha synthetic demo")


def test_hyphen_label():
    assert tools_data.bound_source_info(
        {"database": "alpha-demo", "binding": "public_demo", "release": "2.0"}
    ) == ("alpha_demo", "alpha demo 2.0")


def test_symlink_loop_withheld(tmp_path):
    work = tmp_path / "work"
    (work / "manuscript").mkdir(parents=True)
    (work / "receipts").mkdir()
    (work / "manuscript/manuscript.pdf").symlink_to("manuscript.pdf")
    (work / "receipts/deliverables.json").write_text(
        json.dumps(
            {"files": [{"path": "manuscript/manuscript.pdf", "sha256": "a" * 64}]}
        )
    )
    result = bridge.bridge_deliverables(tmp_path, {}, {})
    assert (
        not result["manuscript.pdf"]
        and result["withheld"]["manuscript.pdf"] == "deliverable_unverified"
        and result["next_action"]
    )
