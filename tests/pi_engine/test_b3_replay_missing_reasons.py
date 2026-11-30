import json
import runpy
import sys
from types import SimpleNamespace

import pytest

from easyicu.pi_engine import receipts
from test_m1c_results import COMPLETE_MANUSCRIPT


def test_replay_discloses_headline_suppression(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("tools/pi_engine")
    from gateway_pi import PiGateway

    sections = ("exposure_summaries", "outcomes")
    unavailable = "Synthetic estimate unavailable."
    estimate = {
        "id": "synthetic-effect",
        "label": "Synthetic effect",
        "measure": "risk difference",
        "method": "synthetic",
        "supported": False,
        "unsupported_reason": unavailable,
    }
    record = dict(question="Synthetic", database="synthetic", estimates=[estimate])
    summaries = {
        section: {"synthetic_headline": {"numerator": 4, "denominator": 40}}
        for section in sections
    }
    calls = [
        {"tool": "pe_results_record", "arguments": record},
        {"tool": "pe_export_package", "arguments": summaries},
    ]
    result_path = tmp_path / "deliverables/result_tables.json"
    dispatch, exported = receipts.dispatch_recorded, {}

    def capture_export(tool, arguments, ctx):
        result = dispatch(tool, arguments, ctx)
        if tool == "pe_export_package" and result["status"] == "ok":
            exported.update(json.loads(result_path.read_text(encoding="utf-8")))
        return result

    phase = "synthetic_replay"
    try:
        manuscript = tmp_path / "manuscript"
        manuscript.mkdir()
        for name in ("manuscript.md", "manuscript.pdf", "references.bib"):
            (manuscript / name).write_text(COMPLETE_MANUSCRIPT if name.endswith(".md") else "Synthetic fixture", encoding="utf-8")
        monkeypatch.setattr(receipts, "dispatch_recorded", capture_export)
        recipe = tmp_path / "code/replay.py"
        PiGateway.write_replay(SimpleNamespace(call_log=calls, source={}), recipe)
        monkeypatch.setattr(sys, "argv", [str(recipe), str(tmp_path)])
        runpy.run_path(str(recipe), run_name="__main__")
        phase = "export_suppression"
        reasons = exported["missing_reasons"]
        for section in sections:
            assert exported[section]["synthetic_headline"]["numerator"] is None
            reason = reasons[f"{section}.synthetic_headline.numerator"]
            assert reason["code"] == "privacy_suppressed" and reason["explanation"]

        phase = "projected_disclosure"
        projected = json.loads(result_path.read_text(encoding="utf-8"))
        for section in sections:
            assert projected[section]["synthetic_headline"]["numerator"] is None
        expected = {estimate["id"]: dict(code="unsupported", explanation=unavailable)}
        prefixes = ("exposure_summaries.", "outcomes.")
        expected |= {key: reasons[key] for key in reasons if key.startswith(prefixes)}
        assert projected["missing_reasons"] == expected
    except (Exception, SystemExit) as error:
        pytest.fail(f"{phase}: {type(error).__name__}", pytrace=False)
