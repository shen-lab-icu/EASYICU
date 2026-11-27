import json
import runpy
import sys
from types import SimpleNamespace

import pytest
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from test_m1c_results import COMPLETE_MANUSCRIPT


def test_replayed_headlines_match_export(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("tools/pi_engine")
    from gateway_pi import PiGateway

    sections = {
        "exposure_summaries": {"baseline_lab": {"numerator": 40, "denominator": 60}},
        "outcomes": {"hospital_death": {"numerator": 20, "denominator": 60}},
    }
    calls = [
        {
            "tool": "pe_results_record",
            "arguments": {"question": "Synthetic parity", "database": "synthetic"},
        },
        {"tool": "pe_export_package", "arguments": sections},
    ]
    recorded, replayed = tmp_path / "recorded", tmp_path / "replayed"
    for root in (recorded, replayed):
        manuscript = root / "manuscript"
        manuscript.mkdir(parents=True)
        for name in ("manuscript.md", "manuscript.pdf", "references.bib"):
            (manuscript / name).write_text(COMPLETE_MANUSCRIPT if name.endswith(".md") else "Synthetic fixture", encoding="utf-8")

    ctx = ToolContext(
        session_id="synthetic",
        run_id="synthetic",
        workspace=recorded,
        source={},
        config=EngineConfig(engine="pi"),
        guard_log=recorded / "guard_log.jsonl",
    )
    phase = "record and export"
    try:
        for call in calls:
            if (
                dispatch_recorded(call["tool"], call["arguments"], ctx)["status"]
                != "ok"
            ):
                raise RuntimeError
        phase = "run generated replay"
        recipe = recorded / "code" / "replay.py"
        PiGateway.write_replay(SimpleNamespace(call_log=calls, source={}), recipe)
        monkeypatch.setattr(sys, "argv", [str(recipe), str(replayed)])
        runpy.run_path(str(recipe), run_name="__main__")

        phase = "raw results parity"
        raw = "results/result_tables.json"
        assert json.loads((recorded / raw).read_text()) == json.loads(
            (replayed / raw).read_text()
        )
        phase = "export headline values"
        path = "deliverables/result_tables.json"
        exported = json.loads((recorded / path).read_text())
        projected = json.loads((replayed / path).read_text())
        for section, entries in sections.items():
            for key, fields in entries.items():
                for field, value in fields.items():
                    assert exported[section][key][field] == value
        phase = "headlines_missing_from_replay_output"
        for section, entries in sections.items():
            for key, fields in entries.items():
                for field in fields:
                    assert (
                        projected[section][key][field] == exported[section][key][field]
                    )
    except (Exception, SystemExit) as error:
        pytest.fail(f"{phase}: {type(error).__name__}", pytrace=False)
