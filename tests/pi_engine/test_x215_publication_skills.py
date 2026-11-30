import json
from pathlib import Path

import pytest

from easyicu.pi_engine import receipts
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.publication_skills import (
    bind_publication_skills,
    publication_snapshot,
)
from easyicu.pi_engine.receipts import RunReceipt, read_receipt
from easyicu.pi_engine.workspace import EngineWorkspace
from tests.pi_engine.test_w3_subagents import (
    SUBAGENT_EXT,
    _base_env,
    _final_text,
    _pi_cli,
    _run_pi_json,
    _write_stub_provider,
)


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({}, {"nature-writing", "nature-figure"}),
        ({"science_skills_enabled": False}, set()),
        ({"nature_writing_skill_enabled": False}, {"nature-figure"}),
    ],
)
def test_settings_selection_matches_registry(settings, expected):
    snapshot = publication_snapshot(settings)
    assert set(snapshot["guidance"]) == expected
    assert all(0 < len(text) <= 6000 for text in snapshot["guidance"].values())
    assert snapshot["applied_skill_ids"] == []


def test_unknown_id_is_advisory_and_known_skill_continues():
    snapshot = publication_snapshot({}, ["unknown", "nature-writing", "unknown"])
    assert list(snapshot["guidance"]) == ["nature-writing"]
    assert snapshot["advisories"] == [
        {"code": "publication_skill_unknown", "severity": "advisory"}
    ]


def _writer_probe(tmp_path: Path, *, enabled=True, early_exit=False):
    cli = _pi_cli()
    env, _, _ = _base_env(tmp_path, cli)
    run = EngineWorkspace(tmp_path / "host", "project", "study").create_run(
        "session", "run", {}, EngineConfig()
    )
    receipt = RunReceipt(run, {}, set())
    bind_publication_skills(
        receipt,
        {
            "nature_writing_skill_enabled": enabled,
            "nature_figure_skill_enabled": False,
        },
    )
    path = run.workspace / "receipts/run_receipt.json"
    captured = tmp_path / "writer_prompt.txt"
    stub = tmp_path / "stub.ts"
    _write_stub_provider(
        stub,
        f"""
        if (sysPrompt.includes("manuscript writer")) {{
          fs.writeFileSync({json.dumps(str(captured))}, sysPrompt, "utf8");
        }} else if (!outputs.length) {{
          msg = mkMsg(model, [{{ type: "toolCall", id: "call", name: "subagent", arguments: {{ agent: "writer", task: "Draft", agentScope: "user" }} }}], "toolUse");
        }} else {{ msg = mkMsg(model, [{{ type: "text", text: "FINISHED" }}], "stop"); }}
    """,
    )
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub)
    env["EASYICU_RUN_RECEIPT_PATH"] = str(path)
    if early_exit:
        child = tmp_path / "early_exit.mjs"
        child.write_text("process.exitCode = 19;\n", encoding="utf-8")
        env["EASYICU_PI_CLI"] = str(child)
    return (
        receipt,
        captured,
        lambda: _run_pi_json(cli, [stub, SUBAGENT_EXT], env, "Write"),
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_writer_receives_run_snapshot_and_receipt_survives_rewrite(tmp_path, enabled):
    receipt, captured, dispatch = _writer_probe(tmp_path, enabled=enabled)
    events = dispatch()
    assert _final_text(events) == "FINISHED"
    prompt = captured.read_text(encoding="utf-8")
    assert ("[Publication skill: nature-writing]" in prompt) is enabled
    if enabled:
        assert publication_snapshot({})["guidance"]["nature-writing"] in prompt
    receipt.record_tool("unregistered", {"status": "ok", "guard": "passed"})
    saved = read_receipt(receipt.run.workspace)["publication_skills"]
    assert saved["applied_skill_ids"] == (["nature-writing"] if enabled else [])


def test_writer_exit_before_provider_request_leaves_guidance_unapplied(tmp_path):
    receipt, captured, dispatch = _writer_probe(tmp_path, early_exit=True)
    events = dispatch()
    result = next(
        event["message"]
        for event in events
        if event["type"] == "message_end" and event["message"]["role"] == "toolResult"
    )
    assert result["isError"] is True
    assert result["content"][0]["text"] == "[subagent_failed] Subagent failed"
    assert result["details"]["results"][0]["exitCode"] == 19
    assert not captured.exists()
    receipt.finish("failed")
    assert (
        read_receipt(receipt.run.workspace)["publication_skills"]["applied_skill_ids"]
        == []
    )


def test_writer_ack_survives_overlapping_host_receipt_replace(tmp_path, monkeypatch):
    receipt, captured, dispatch = _writer_probe(tmp_path)
    replace = receipts.atomic_write
    workspace = receipt.run.workspace

    def replace_after_writer(path, content):
        if not captured.exists():
            assert json.loads(content)["publication_skills"]["applied_skill_ids"] == []
            assert _final_text(dispatch()) == "FINISHED"
            assert "[Publication skill: nature-writing]" in captured.read_text()
        replace(path, content)

    monkeypatch.setattr(receipts, "atomic_write", replace_after_writer)
    receipt.record_tool("unregistered", {"status": "ok", "guard": "passed"})
    receipt.finish("done")
    saved = read_receipt(workspace)
    assert saved["publication_skills"]["applied_skill_ids"] == ["nature-writing"]
    assert saved["status"] == "done"
    assert [call["tool"] for call in saved["tools_called"]] == ["unknown_tool"]


@pytest.mark.parametrize("kind", ["truncated", "null", "blank", "partial", "wrong_run"])
def test_bad_writer_binding_is_ignored(tmp_path, kind):
    receipt, captured, dispatch = _writer_probe(tmp_path)
    path = receipt.run.workspace / receipts.RECEIPT_FILE
    snapshot = read_receipt(receipt.run.workspace)
    if kind == "blank":
        snapshot["publication_skills"]["guidance"]["nature-writing"] = "  "
    elif kind == "partial":
        del snapshot["publication_skills"]["guidance"]
    elif kind == "wrong_run":
        snapshot["run_id"] = "another-run"
    path.write_text({"truncated": "{", "null": "null"}.get(kind, json.dumps(snapshot)))
    assert _final_text(dispatch()) == "FINISHED"
    assert "[Publication skill:" not in captured.read_text()
    receipt.finish("done")
    assert (
        read_receipt(receipt.run.workspace)["publication_skills"]["applied_skill_ids"]
        == []
    )
