import json
import os
from base64 import b64decode
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.runtime_artifacts import write_run_checkpoint
from easyicu.research_agent.figures.skill import _register_publication_figure_bundle
from tools.pi_engine.gateway_pi import _prepare_attachment


@pytest.fixture
def figure(tmp_path):
    root = tmp_path / "work"
    store = EvidenceStore(root)
    store.register_json(
        kind="statistic",
        description="Aggregate",
        evidence_id="summary",
        filename="summary.json",
        payload={"n_patients": 40},
    )
    png, contract = root / "plot.png", root / "contract.json"
    Image.new("RGB", (8, 8)).save(png)
    contract.write_text("{}")
    panel = SimpleNamespace(role="primary_estimand", title="Aggregate")
    _, (record,) = _register_publication_figure_bundle(
        evidence=store,
        paths={"png": png, "contract": contract},
        prompt_pack_version=None,
        contract=SimpleNamespace(figure_id="plot", panels=[panel]),
        source_evidence_ids=["summary"],
    )
    config = EngineConfig(engine="pi", allow_external_figure_upload=True)
    ctx = ToolContext("session", tmp_path.name, root, {}, config, root / "guard.jsonl")
    step = {"step_id": "plot", "status": "ok", "evidence_ids": [record.evidence_id]}
    checkpoint = {"run_id": ctx.run_id, "per_step_records": [step]}
    write_run_checkpoint(root / "manifest.json", checkpoint)
    audit = store.get(record.metadata["figure_privacy_audit_evidence_id"])
    return ctx, root / record.relative_path, root / audit.relative_path


def _check(ctx, path):
    ref = path.relative_to(ctx.workspace).as_posix()
    args = {"figure_path": ref, "strategy": "external"}
    return dispatch("pe_validators_visual_qa", args, ctx)


def test_external_dispatch(figure):
    ctx, path, audit = figure
    assert _check(ctx, path)["status"] == "ok"
    disabled = replace(ctx, config=EngineConfig(engine="pi"))
    assert _check(disabled, path)["status"] == "error"
    manifest = ctx.workspace / "manifest.json"
    rogue = path.with_name("unregistered.png")
    rogue.write_bytes(path.read_bytes())
    assert _check(ctx, rogue)["error_code"] == "figure_upload_refused"
    corruptions = (path.read_bytes() + b"x", b"{}", b'{ "run_id": "", "run_id": "" }')
    for candidate, corrupt in zip((path, audit, manifest), corruptions, strict=True):
        original = candidate.read_bytes()
        candidate.write_bytes(corrupt)
        assert _check(ctx, path)["error_code"] == "figure_upload_refused"
        candidate.unlink()
        assert _check(ctx, path)["error_code"] == "figure_upload_refused"
        candidate.write_bytes(original)
    for link in (path.symlink_to, path.hardlink_to, lambda _: os.mkfifo(path)):
        path.unlink()
        link(rogue)
        assert _check(ctx, path)["error_code"] == "figure_upload_refused"
    path.unlink()
    path.write_bytes(rogue.read_bytes())
    write_run_checkpoint(manifest, {"run_id": ctx.run_id, "per_step_records": []})
    assert _check(ctx, path)["error_code"] == "figure_upload_refused"


def test_local_dispatch(figure):
    ctx, _, _ = figure
    (ctx.workspace / "tables").mkdir()
    code = """from pathlib import Path
Path('figures/chart.svg').write_text('<svg/>')
print('{"aggregates":{"rare":{"n":3},"common":{"n":42}}}')"""
    result = dispatch("pe_sandbox_run_python", {"code": code}, ctx)
    assert result["status"] == "ok"
    assert result["data"]["aggregates"] == {"rare": {"n": "<10"}, "common": {"n": 40}}
    assert any(path.endswith("/chart.svg") for path in result["files"])


def test_transport(figure):
    ctx, path, _ = figure
    output = {"type": "function_call_output", "output": json.dumps(_check(ctx, path))}
    request = {"input": [output]}
    gateway = SimpleNamespace(run=ctx.workspace.parent, config=ctx.config)
    gateway.stub, gateway.relay = False, True
    receipt = _prepare_attachment(request, gateway)
    image = request["input"][-1]["content"][0]["image_url"]
    assert b64decode(image.split(",", 1)[1]) == path.read_bytes()
    assert receipt["privacy_audit_sha256"] and receipt["checkpoint_sequence"]
    with pytest.raises(ValueError, match="Direct attachments"):
        _prepare_attachment(request, gateway)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(RuntimeError):
        _prepare_attachment({"input": [output]}, gateway)
