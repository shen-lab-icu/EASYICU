import json
import runpy
from types import SimpleNamespace

import pytest
import test_g9_review as helpers

from easyicu.pi_engine.registry import dispatch

ctx = helpers.ctx
write = helpers.write


def read(ctx):
    return dispatch("pe_validators_replication_claims", {"from_records": True}, ctx)


def test_empty_estimates_is_audited(ctx):
    write(ctx, "manuscript/manuscript.md", "## Methods\nReplication with EasyICU.")
    write(ctx, "results/replay_deviation.json", {"estimates": {}, "summary": {}})
    result = read(ctx)
    assert result["data"].get("replay_status") == "no_estimates"


@pytest.mark.parametrize("version", [1, None])
def test_additive_fields_and_legacy_version(ctx, version):
    write(ctx, "manuscript/manuscript.md", "## Methods\nReplication with EasyICU.")
    report = {"estimates": {}, "summary": {}, "extra": "ignored"}
    if version is not None:
        report["schema_version"] = version
    write(ctx, "results/replay_deviation.json", report)
    assert read(ctx)["data"].get("replay_status") == "no_estimates"


def test_additive_delta_fields(ctx):
    write(ctx, "manuscript/manuscript.md", "## Methods\nReplication with EasyICU.")
    delta = {
        "recorded": 1.0,
        "replayed": 1.0,
        "abs_diff": 0.0,
        "rel_diff": 0.0,
        "tolerance": 0.1,
        "passed": True,
        "extra": "ignored",
    }
    write(
        ctx,
        "results/replay_deviation.json",
        {"estimates": {"synthetic": delta}, "summary": {"ref_remaps": 1}},
    )
    assert read(ctx)["status"] == "ok"


@pytest.mark.parametrize(
    "content,reason",
    [
        ("{", "replay_artifact_unreadable"),
        ('{"estimates":{},"summary":{"x":NaN}}', "replay_artifact_unreadable"),
        (
            '{"schema_version":2,"estimates":{},"summary":{}}',
            "replay_schema_unsupported",
        ),
        (
            '{"estimates": {}, "summary": {}, "extra": NaN}',
            "replay_artifact_unreadable",
        ),
    ],
)
def test_unreadable_or_future_version(ctx, content, reason):
    write(ctx, "manuscript/manuscript.md", "## Methods\nReplication with EasyICU.")
    write(ctx, "results/replay_deviation.json", content)
    result = read(ctx)
    assert result.get("error_code") == "pe_tool_failed"
    assert result["data"].get("reason") == reason


@pytest.mark.parametrize(
    "mode", ["error", "exception", "drift", "success", "nonstring"]
)
def test_writer_continues_and_preserves_only_passed_refs(ctx, monkeypatch, mode):
    monkeypatch.syspath_prepend("tools/pi_engine")
    import gateway_pi

    before = {
        "id": "old",
        "estimate": 1.0,
        "label": "x",
        "measure": "x",
        "supported": True,
    }
    after = {
        **before,
        "id": True if mode == "nonstring" else "new",
        "estimate": 2.0 if mode == "drift" else 1.0,
    }
    calls = [
        {"tool": "first", "arguments": {}, "estimates": [before]},
        {"tool": "second", "arguments": {"estimate_ref": "old"}, "estimates": []},
    ]
    script = ctx.workspace / "code" / "replay.py"
    gateway_pi.PiGateway.write_replay(
        SimpleNamespace(call_log=calls, source={}), script
    )
    main = runpy.run_path(str(script))["main"]
    seen = []

    def dispatch_call(tool, args, _ctx):
        seen.append(args)
        if tool == "first" and mode == "exception":
            raise RuntimeError()
        if tool == "first" and mode == "error":
            return {"status": "error", "error_code": "synthetic_failure"}
        return {
            "status": "ok",
            "data": {"estimates": [after] if tool == "first" else []},
        }

    main.__globals__["dispatch_recorded"] = dispatch_call
    (ctx.workspace / "results").mkdir(exist_ok=True)
    (ctx.workspace / "results/result_tables.json").write_text("{}", encoding="utf-8")
    if mode in {"error", "exception", "drift"}:
        with pytest.raises(SystemExit):
            main(ctx.workspace)
    else:
        main(ctx.workspace)
    report = json.loads((ctx.workspace / "results/replay_deviation.json").read_text())
    assert report["schema_version"] == 1
    failed = mode in {"error", "exception", "drift"}
    assert [row["passed"] for row in report["calls"]] == [not failed, True]
    if failed:
        assert (
            report["calls"][0]["error"]
            == {
                "error": "synthetic_failure",
                "exception": "RuntimeError",
                "drift": "replay_estimate_mismatch",
            }[mode]
        )
    assert seen[1]["estimate_ref"] == ("new" if mode == "success" else "old")
    assert report["summary"]["ref_remaps"] == (1 if mode == "success" else 0)
