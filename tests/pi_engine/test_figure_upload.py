import json
import os
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.tools_results import _authorize_figure, _read_figure_audit
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.runtime_artifacts import write_run_checkpoint
from easyicu.research_agent.figures.skill import _register_publication_figure_bundle


@pytest.fixture
def figure(tmp_path, request):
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
    variant = getattr(request, "param", None)
    if variant == "fake":
        png.write_bytes(b"\x89PNG\r\n\x1a\nsubject_id=98765432,n=2")
    else:
        metadata = PngInfo()
        if variant == "metadata":
            metadata.add_text(
                "comment", "subject_id=98765432,n=3,admit_time=2020-01-02"
            )
        Image.new("RGB", (8, 8)).save(png, pnginfo=metadata)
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
    ref = path.relative_to(ctx.workspace).as_posix()
    payload, receipt = _authorize_figure(ctx.workspace, ctx.run_id, ctx.config, ref)
    assert payload == path.read_bytes()
    assert receipt["privacy_audit_sha256"] and receipt["checkpoint_sequence"]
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


@pytest.mark.parametrize("figure", ["metadata", "fake"], indirect=True)
def test_registered_png_still_needs_guard(figure):
    ctx, path, _ = figure
    assert _check(ctx, path)["error_code"] == "figure_upload_refused"


def test_audit_links(figure):
    ctx, path, audit = figure
    target = audit.rename(audit.with_name("same.json"))
    for link in (audit.symlink_to, audit.hardlink_to, lambda _: os.mkfifo(audit)):
        link(target)
        assert _check(ctx, path)["error_code"] == "figure_upload_refused"
        audit.unlink()
    audit.write_text('{"aggregate_only": false, "aggregate_only": true}')
    with pytest.raises(ValueError, match="duplicate_key"):
        _read_figure_audit(ctx.workspace, str(audit.relative_to(ctx.workspace)))


@pytest.fixture
def model_gateway(figure, monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "tools/pi_engine")
    )
    from tools.pi_engine.gateway_pi import PiGateway, _PiGatewayHandler

    ctx, _, _ = figure
    with PiGateway(
        "\0lb-f148x-" + ctx.run_id,
        run=ctx.workspace.parent,
        stage={},
        config=ctx.config,
        allowed_tools={"pe_validators_visual_qa"},
        model="synthetic",
        stub=False,
        relay="http://127.0.0.1/v1",
        api_key=None,
        proxy_env=None,
        node_bin=None,
        pi_modules=None,
        event_sink=StringIO(),
        guard_sink=StringIO(),
        events_cls=dict,
        utc_now_fn=str,
        source_override={},
    ) as gateway:
        gateway.scope_checked = True  # X162: media and tool turns, not the first-prompt gate
        handler = object.__new__(_PiGatewayHandler)
        handler.server = gateway
        statuses, forwarded = [], []
        handler._send = lambda status, *_: statuses.append(status)
        handler._forward_relay = lambda payload, _: forwarded.append(payload)
        yield handler, statuses, forwarded


def test_model_refuses_media_everywhere(model_gateway):
    handler, statuses, forwarded = model_gateway
    image = {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}
    url = {"type": "image_url", "image_url": "https://example.invalid/plot.png"}
    cases = (
        {"input": [{"role": "user", "content": [image]}]},
        {"input": [{"role": "user", "content": [{"type": "file", "data": "eA=="}]}]},
        {"messages": [{"role": "user", "content": [url]}]},
        {"metadata": {"nested": ["data:image/png;base64,iVBORw0KGgo="]}},
    )
    for extra in cases:
        handler._handle_model(_request(**extra))
        assert statuses.pop() == 400 and forwarded == []


def _request(**extra):
    tools = [{"type": "function", "name": "pe_validators_visual_qa"}]
    return {"model": "synthetic", "stream": True, "tools": tools, **extra}


def test_live_gateway_keeps_upload_disabled(model_gateway, figure):
    handler, _, _ = model_gateway
    ctx, path, _ = figure
    result = _check(replace(ctx, config=handler.server.config), path)
    assert result["error_code"] == "figure_upload_refused"


def test_tool_output_is_opaque(model_gateway, monkeypatch):
    from easyicu.pi_engine import receipts

    handler, statuses, forwarded = model_gateway
    result = {"status": "ok", "data": None}
    monkeypatch.setattr(receipts, "dispatch_recorded", lambda *_: result)
    assert handler.server.dispatch_tool("pe_validators_visual_qa", {}) == result
    for payload in (
        '["external_figure"]',
        '{"status":"ok","data":null,"external_figure":"x"}',
        'note: "external_figure" is disabled',
        '{"status":"ok","data":{"external_figure":"evidence/synthetic.png"}}',
    ):
        request = _request(input=[{"type": "function_call_output", "output": payload}])
        handler._handle_model(request)
        assert json.loads(forwarded[-1]) == request and len(request["input"]) == 1
    assert statuses == []
