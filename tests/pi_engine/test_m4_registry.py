from importlib import import_module
from types import ModuleType
import sys

import pytest
from pydantic import BaseModel, ConfigDict

from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ToolResult, ToolSpec


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


@pytest.fixture
def engine(tmp_path, monkeypatch):
    from easyicu.pi_engine import guard, registry

    # Load the real plan verifier before replacing the tool modules with stubs.
    import_module("easyicu.pi_engine.discovery_safeguards")
    calls = []
    logs = []

    def run(params, ctx):
        calls.append(params)
        if not params.enabled:
            raise RuntimeError("private exception text")
        return ToolResult(status="ok", summary="Measured", data={"n": 20})

    def tool(group):
        return ToolSpec(f"pe_{group}_measure", group, "Measure a synthetic cohort.", Parameters, run)

    for module_name, groups in {
        "tools_data": ["data", "concepts"],
        "tools_methods": ["methods"],
        "tools_results": ["results", "export"],
        "validators": ["validators"],
    }.items():
        name = f"easyicu.pi_engine.{module_name}"
        module = ModuleType(name)
        module.TOOLS = tuple(tool(group) for group in groups)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "easyicu.pi_engine.sandbox", None)
    monkeypatch.setitem(sys.modules, "easyicu.pi_engine.ideas_signals", None)
    monkeypatch.setattr(registry, "_TOOL_MODULES", ("tools_data", "tools_methods", "tools_results", "validators", "sandbox"))
    monkeypatch.setattr(guard, "guard_output", lambda payload, ctx: (payload, "passed"))
    monkeypatch.setattr(guard, "log_guard", lambda *args: logs.append(args[1:3]))
    context = ToolContext("session", "run", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard_log.jsonl")
    return registry, guard, context, calls, logs


def test_catalog_applies_all_tool_toggles(engine):
    registry, _, _, _, _ = engine
    config = EngineConfig(
        engine="pi", raw_tables_mode=True, disabled_tool_groups=("methods",),
        disabled_tools=("pe_export_measure",),
    )
    rows = registry.catalog(config)
    assert [row["name"] for row in rows] == ["pe_data_measure", "pe_results_measure", "pe_validators_measure"]
    assert rows[0]["parameters"]["required"] == ["enabled"]


def test_dispatch_validates_and_guards_errors(engine):
    registry, guard, context, calls, logs = engine
    guard_inputs = []
    original = guard.guard_output

    def capture(payload, ctx):
        guard_inputs.append(payload)
        return original(payload, ctx)

    guard.guard_output = capture
    invalid = registry.dispatch("pe_methods_measure", {"unexpected": "private"}, context)
    failed = registry.dispatch("pe_methods_measure", {"enabled": False}, context)
    assert [result["error_code"] for result in (invalid, failed)] == [
        "pe_invalid_arguments", "pe_tool_failed",
    ]
    assert [payload["status"] for payload in guard_inputs] == ["error", "error"]
    assert len(calls) == 1
    assert len(logs) == len(guard_inputs)
    assert "private" not in str(guard_inputs)


def test_blocked_output_cannot_report_success_or_expose_payload(engine, monkeypatch):
    registry, guard, context, _, logs = engine
    monkeypatch.setattr(guard, "guard_output", lambda payload, ctx: (payload, "blocked"))
    result = registry.dispatch("pe_methods_measure", {"enabled": True}, context)
    assert (result["status"], result["data"], result["files"]) == ("error", {}, [])
    assert "Measured" not in result["summary"]
    assert logs == [("pe_methods_measure", "blocked")]


def test_guard_logging_failure_closes_output(engine, monkeypatch):
    registry, guard, context, _, _ = engine

    def failed_log(*args):
        raise OSError("private exception text")

    monkeypatch.setattr(guard, "log_guard", failed_log)
    result = registry.dispatch("pe_methods_measure", {"enabled": True}, context)
    assert (result["status"], result["guard"], result["data"]) == ("error", "blocked", {})
