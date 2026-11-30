import json
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("enabled", [True, False])
def test_writer_receives_run_snapshot_and_receipt_survives_rewrite(
    tmp_path: Path, enabled
):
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
    events = _run_pi_json(cli, [stub, SUBAGENT_EXT], env, "Write")
    assert _final_text(events) == "FINISHED"
    prompt = captured.read_text(encoding="utf-8")
    assert ("[Publication skill: nature-writing]" in prompt) is enabled
    if enabled:
        assert publication_snapshot({})["guidance"]["nature-writing"] in prompt
    receipt.record_tool("unregistered", {"status": "ok", "guard": "passed"})
    saved = read_receipt(run.workspace)["publication_skills"]
    assert saved["applied_skill_ids"] == (["nature-writing"] if enabled else [])
