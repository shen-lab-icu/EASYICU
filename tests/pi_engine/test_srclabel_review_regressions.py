from pathlib import Path
import sys

import pytest

from easyicu.pi_engine import tools_data, validators_w2
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import gateway_pi
import launch_pi


def context(path, **source):
    return ToolContext(
        "test", "test", path, source, EngineConfig(engine="pi"), path / "guard"
    )


def findings(ctx, name):
    doc = ResultsDocument(
        question="Synthetic",
        database=name,
        definitions=[],
        cohort_flow=[],
        estimates=[],
    )
    return list(validators_w2._source(doc, validators_w2._SourceParams(), ctx))


@pytest.mark.parametrize(
    "binding,database,label",
    [
        ("public_demo", "miiv", None),
        ("synthetic", "miiv", None),
        ("evaluator_snapshot", "miiv", None),
        ("public_demo", "miiv", "MIMIC-IV Clinical Database Demo"),
        ("public_demo", "eicu", None),
    ],
)
def test_emitted_label_accepted(tmp_path, binding, database, label):
    ctx = context(
        tmp_path,
        database=database,
        format="csv.gz",
        binding=binding,
        release="2.2",
        label=label,
    )
    emitted = tools_data._sources(tools_data.EmptyParams(), ctx).data["bound_source"][
        "label"
    ]
    assert not findings(ctx, emitted)


@pytest.mark.parametrize(
    "label", ["miiv-demo-2.2", "demo-miiv", "miiv_demo_extra", "miiv.demo.2.2"]
)
def test_full_binding_rejects_demo_token(tmp_path, label):
    ctx = context(tmp_path, database="miiv", binding="evaluator_snapshot", label=label)
    assert findings(ctx, label)
    ctx.source["label"] = "miiv demo 2.2"
    assert findings(ctx, "miiv demo 2.2")
    ctx.source["label"] = "miiv-demography"
    assert not findings(ctx, "miiv-demography")


@pytest.mark.parametrize(
    "stage",
    [
        {"source_version": "synthetic"},
        {"source_version": "2.2"},
    ],
)
def test_stage_version_sets_binding(tmp_path, stage):
    source = gateway_pi.bound_source(
        tmp_path, {"db": "miiv", "raw_directory": "sample", **stage}
    )
    assert source["binding"] == (
        "synthetic" if stage["source_version"] == "synthetic" else "public_demo"
    )
    assert (
        launch_pi.engine_identity(source=source)["source_binding"]["kind"]
        == source["binding"]
    )


def test_receipt_does_not_forward_unpopulated_label():
    source = {"database": "miiv", "binding": "public_demo", "label": "invented label"}
    assert "label" not in launch_pi.engine_identity(source=source)["source_binding"]


def test_default_label_has_one_demo():
    _, label = tools_data.bound_source_info(
        {"database": "eicu_demo", "binding": "public_demo", "release": "2.0"}
    )
    assert label == "eicu demo 2.0"
