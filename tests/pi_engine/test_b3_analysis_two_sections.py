"""S2508 export contract using synthetic tool calls and scripts."""

import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import parse_sandbox_streams
from easyicu.pi_engine.registry import dispatch
from tests.pi_engine.test_m1c_results import COMPLETE_MANUSCRIPT

ENGINE = "# === SECTION 1: ENGINE-GENERATED — replay of governed pe_* calls ==="
AGENT = "# === SECTION 2: AGENT-WRITTEN sandbox scripts (parsed, exit 0, run order) ==="
TOOLS = Path(__file__).resolve().parents[2] / "tools/pi_engine"
SANDBOX = "pe_sandbox_run_python"


def certify_export(work, database="miiv"):
    ctx = ToolContext(
        "synthetic", "synthetic", work, {}, EngineConfig(engine="pi"), work / "guard.jsonl"
    )
    record = dispatch("pe_results_record", {"question": "Synthetic study", "database": database}, ctx)
    assert record["status"] == "ok", record.get("error_code")
    manuscript = work / "manuscript"
    manuscript.mkdir(exist_ok=True)
    (manuscript / "manuscript.md").write_text(COMPLETE_MANUSCRIPT, encoding="utf-8")
    (manuscript / "manuscript.pdf").write_bytes(b"%PDF synthetic\n")
    (manuscript / "references.bib").write_text("@misc{synthetic, title={Synthetic study}}\n", encoding="utf-8")
    exported = dispatch("pe_export_package", {}, ctx)
    assert exported["status"] == "ok", exported.get("error_code")


@pytest.fixture
def export(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    from deliverables_bridge import bridge_deliverables
    from gateway_pi import PiGateway

    work = tmp_path / "work"
    code = work / "code"
    code.mkdir(parents=True)
    certify_export(work)
    replay = SimpleNamespace(
        call_log=[{"tool": "pe_data_sources", "arguments": {}, "order": 1}],
        source={"database": "miiv", "format": "csv.gz"},
    )
    PiGateway.write_replay(replay, code / "pe_tool_replay.py")
    records = [{"tool": "pe_data_sources", "status": "ok", "order": 1}]

    def sandbox(name, source, order, *, error=None, data=None):
        path = code / f"sandbox-{name}" / "analysis.py"
        path.parent.mkdir()
        path.write_text(source, encoding="utf-8")
        records.append(
            {
                "tool": SANDBOX,
                "status": "error" if error else "ok",
                "error_code": error,
                "order": order,
                "sandbox_script": path.relative_to(work).as_posix(),
                "data": data or {},
            }
        )
        return path.relative_to(code).as_posix()

    def write():
        (tmp_path / "guard.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        bridge_deliverables(tmp_path, {}, {})
        return work / "deliverables/analysis.py"

    return SimpleNamespace(sandbox=sandbox, write=write, work=work, code=code)


def test_tool_only_export_has_two_sections(export):
    path = export.write()
    assert path.is_file(), "tool-only analysis was omitted"
    source = path.read_text(encoding="utf-8")
    assert source.startswith(ENGINE + "\n"), "engine marker was omitted"
    replay, marker, agent = source.partition(AGENT + "\n")
    assert marker, "agent marker was omitted"
    assert "pe_data_sources" in replay
    spec = importlib.util.spec_from_file_location("exported_analysis", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    expected = 'if __name__ == "__main__":\n    _finish_replay(Path(args[0]), replay_refs)'
    assert ast.dump(ast.parse(agent)) == ast.dump(ast.parse(expected))
    ast.parse(source)


def test_mixed_export_uses_ordered_successful_sandbox_records(export):
    last = export.sandbox("last", "print('last-success')\n", 5)
    invalid = export.sandbox("invalid", "def malformed(\n", 3, error="sandbox_failed")
    failed = export.sandbox(
        "failed", "raise RuntimeError('failed-body')\n", 4, error="sandbox_failed"
    )
    first = export.sandbox("first", "print('first-success')\n", 2)
    (export.code / "unrecorded.py").write_text(
        "print('unrecorded-body')\n", encoding="utf-8"
    )

    existing = export.work / "deliverables/analysis.py"
    existing.parent.mkdir(exist_ok=True)
    existing.write_text("# stale export\n", encoding="utf-8")

    source = export.write().read_text(encoding="utf-8")
    agent = source.partition(AGENT + "\n")[2]
    assert agent, "the recorded scripts were not exported"
    assert agent.index(f"# --- {first} ---") < agent.index(f"# --- {last} ---")
    assert "first-success" in agent and "last-success" in agent
    assert f"# {invalid}: parse_error" in agent
    assert f"# {failed}: nonzero_exit" in agent
    assert f"# --- {invalid} ---" not in agent and f"# --- {failed} ---" not in agent
    assert "malformed" not in agent and "failed-body" not in agent
    assert "unrecorded-body" not in agent
    ast.parse(source)


def test_combined_analysis_executes_replay_and_scripts(export):
    export.sandbox(
        "future",
        "from __future__ import annotations\n"
        "def sample() -> UndefinedType: pass\n"
        "print('first-ran')\n"
        "raise SystemExit(0)\n",
        2,
    )
    export.sandbox("next", "print('next-ran')\n", 3)
    path = export.write()
    (export.work / "results").mkdir(exist_ok=True)
    (export.work / "results/result_tables.json").write_text("{}", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "deliverables/analysis.py"],
        cwd=path.parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, "running the combined analysis failed"
    assert proc.stdout.startswith("pe_data_sources ok"), "the engine replay did not run"
    assert proc.stdout.splitlines()[-2:] == ["first-ran", "next-ran"]


def test_neither_section_contains_rejected_row_output(export):
    rejected_unit = {"stay_id": "synthetic-row-label", "measure": "synthetic-row-value"}
    with pytest.raises(ValueError):
        parse_sandbox_streams(json.dumps(rejected_unit).encode(), b"")
    export.sandbox(
        "rejected",
        f"print({rejected_unit!r})\n",
        2,
        error="sandbox_output_rejected",
        data=rejected_unit,
    )
    export.sandbox("clean", "print('aggregate-only')\n", 3)
    path = export.write()
    source = path.read_text(encoding="utf-8")
    assert all(value not in source for value in rejected_unit.values()), (
        "rejected row data leaked"
    )
    assert "aggregate-only" in source.partition(AGENT + "\n")[2], (
        "clean sandbox code was omitted"
    )
