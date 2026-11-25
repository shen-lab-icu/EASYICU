import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "pi_engine"
sys.path.insert(0, str(TOOLS))
import deliverables_bridge
import gateway_pi


SITE = '\nimport json\nfrom easyicu.pi_engine import receipts\n\ndef synthetic_dispatch(name, arguments, ctx):\n    if "document" in arguments:\n        path = ctx.workspace / "results/result_tables.json"\n        path.parent.mkdir(parents=True, exist_ok=True)\n        path.write_text(json.dumps(arguments["document"]), encoding="utf-8")\n    if "nonfinite" in arguments:\n        arguments = dict(arguments, invalid_document=\'{"ignored": \' + arguments["nonfinite"] + "}")\n    if "invalid_document" in arguments:\n        path = ctx.workspace / "results/result_tables.json"\n        path.parent.mkdir(parents=True, exist_ok=True)\n        path.write_text(arguments["invalid_document"] if "nonfinite" in arguments else "{", encoding="utf-8")\n    if "expected_ref" in arguments and arguments.get("ref") != arguments["expected_ref"]:\n        return {"status": "error", "error_code": "reference_mismatch"}\n    return {"status": "ok", "data": {"estimates": arguments.get("returned", [])}}\nreceipts.dispatch_recorded = synthetic_dispatch\n'


def shape(name):
    estimate = {"id": "new", "label": "effect", "estimate": 0.5}
    if name == "S":
        return {"estimates": [estimate]}, []
    if name == "T":
        return {
            "cohort_flow": [{"step": f"step-{i}", "n": 40 - i * 10} for i in range(4)],
            "tables": [{"id": "flow_results", "title": "Flow", "columns": ["stage"],
                        "rows": [[f"stage-{i}"] for i in range(5)]}],
        }, []
    return {
        "cohort_flow": [{"step": "included", "n": 40}],
        "definitions": [{"role": "exposure", "key": "exposure"}],
        "estimates": [estimate],
        "tables": [{"id": "flow_results", "rows": [["combined"]]},
                   {"id": "outcome_results", "rows": [["combined"]]}],
    }, [estimate]


def make_recipe(tmp_path, document, estimates=None, sandbox=False, missing=False, fail=False, nonfinite=None):
    run = tmp_path / "run"
    code = run / "work" / "code"
    code.mkdir(parents=True)
    calls = [{"tool": "pe_synthetic", "arguments": {"document": document, "returned": estimates or []},
              "estimates": estimates or [], "order": 1}]
    if fail:
        calls[0]["arguments"]["expected_ref"] = "fixture_ref"
    if nonfinite is not None:
        calls[0]["arguments"] = {"nonfinite": nonfinite}
    if estimates:
        calls[0]["estimates"] = [dict(estimates[0], id="old")]
        calls.append({"tool": "pe_replicate", "arguments": {"ref": "old", "expected_ref": "new"}, "order": 2})
    records = []
    if sandbox:
        calls.append({"tool": "pe_sandbox_run_python", "arguments": {}, "order": 3})
        script = code / "sandbox-3" / "analysis.py"
        script.parent.mkdir()
        if not missing:
            script.write_text("from pathlib import Path\nPath('section-two-ran').touch()\n", encoding="utf-8")
        records.append({"order": 3, "tool": "pe_sandbox_run_python", "status": "ok",
                        "sandbox_script": "code/sandbox-3/analysis.py"})
    gateway_pi.PiGateway.write_replay(SimpleNamespace(call_log=calls, source={}), code / "analysis.py")
    (run / "guard.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    recipe = run / "work" / "deliverables" / "analysis.py"
    deliverables_bridge._write_analysis(run, code / "analysis.py", recipe)
    return recipe


def execute(tmp_path, recipe):
    workspace = tmp_path / "fresh"
    workspace.mkdir()
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "sitecustomize.py").write_text(SITE, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(stub) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, str(recipe), str(workspace)], cwd=workspace,
                          env=env, capture_output=True, text=True, check=False)
    return workspace, proc


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


@pytest.mark.parametrize("name", ["S", "T", "F"])
def test_projection_matches_harness_contract(tmp_path, name):
    doc, estimates = shape(name)
    recipe = make_recipe(tmp_path, doc, estimates)
    workspace, proc = execute(tmp_path, recipe)
    assert proc.returncode == 0
    raw = json.loads((workspace / "results/result_tables.json").read_text())
    actual = json.loads((workspace / "deliverables/result_tables.json").read_text())
    expected_doc = {**raw, "estimates": [dict(estimates[0], id="old")]} if estimates else raw
    assert canonical(actual) == canonical(deliverables_bridge.project_results_document(expected_doc))
    if name == "T":
        assert len([row for row in actual["cohort_flow"] if "denominator" in row]) == 4
        assert len(actual["exposure_summaries"]["flow_results"]["rows"]) == 5


def test_sandbox_call_runs_only_in_section_two(tmp_path):
    doc, _ = shape("S")
    workspace, proc = execute(tmp_path, make_recipe(tmp_path, doc, sandbox=True))
    report = json.loads((workspace / "results/replay_deviation.json").read_text())
    row = next(row for row in report["calls"] if row["tool"] == "pe_sandbox_run_python")
    assert proc.returncode == 0
    assert row["replayed_in"] == "section2" and row["passed"]
    assert row["script"] == "code/sandbox-3/analysis.py"
    assert (workspace / "section-two-ran").exists()


def test_sandbox_script_missing_is_failure(tmp_path):
    doc, _ = shape("S")
    workspace, proc = execute(tmp_path, make_recipe(tmp_path, doc, sandbox=True, missing=True))
    report = json.loads((workspace / "results/replay_deviation.json").read_text())
    assert proc.returncode != 0
    assert any(row.get("error") == "sandbox_script_missing" for row in report["calls"])


@pytest.mark.parametrize(("replacement", "error"), [
                                                   ("invalid_document", "JSONDecodeError")])
def test_missing_raw_records_typed_deviation(tmp_path, replacement, error):
    recipe = make_recipe(tmp_path, {})
    source = recipe.read_text().replace('"document": {}', f'"{replacement}": {{}}')
    recipe.write_text(source)
    workspace, proc = execute(tmp_path, recipe)
    report = json.loads((workspace / "results/replay_deviation.json").read_text())
    assert proc.returncode != 0
    assert not (workspace / "deliverables/result_tables.json").exists()
    assert any(row.get("error") == error for row in report["calls"])


def test_projection_source_drift_and_single_invocation(tmp_path, monkeypatch):
    import ast
    import importlib.util

    original = Path(deliverables_bridge.__file__).read_text(encoding="utf-8")
    tree = ast.parse(original)
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef)
                and item.name == "project_results_document")
    lines = original.splitlines(keepends=True)
    lines[node.body[0].lineno - 1:node.end_lineno] = [
        '    count = globals().get("_projection_count", 0) + 1\n',
        '    globals()["_projection_count"] = count\n',
        '    return {"drift_marker": True, "calls": count}\n',
    ]
    scratch = tmp_path / "deliverables_bridge.py"
    scratch.write_text("".join(lines), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("scratch_bridge", scratch)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "deliverables_bridge", module)
    doc, _ = shape("T")
    workspace, proc = execute(tmp_path, make_recipe(tmp_path, doc))
    assert proc.returncode == 0
    actual = json.loads((workspace / "deliverables/result_tables.json").read_text())
    assert actual == {"drift_marker": True, "calls": 1}


def test_tool_failure_skips_projection_and_section_two(tmp_path):
    doc, _ = shape("S")
    workspace, proc = execute(tmp_path, make_recipe(tmp_path, doc, sandbox=True, fail=True))
    assert proc.returncode == 1
    assert (workspace / "results/result_tables.json").is_file()
    assert not (workspace / "deliverables/result_tables.json").exists()
    assert not (workspace / "section-two-ran").exists()
    assert proc.stderr.strip().endswith("pe_synthetic: reference_mismatch")


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e500"])
def test_nonfinite_raw_replay_is_typed_failure(tmp_path, token):
    recipe = make_recipe(tmp_path, {}, nonfinite=token)
    workspace, proc = execute(tmp_path, recipe)
    assert proc.returncode == 1
    assert not (workspace / "deliverables/result_tables.json").exists()
    report = json.loads((workspace / "results/replay_deviation.json").read_text())
    assert report["calls"][-1] == {"tool": "project_results_document", "passed": False, "error": "ValueError"}


def test_absent_raw_document_is_not_projected(tmp_path):
    recipe = make_recipe(tmp_path, {})
    recipe.write_text(recipe.read_text().replace('"document": {}', '"unused": {}'))
    workspace, proc = execute(tmp_path, recipe)
    assert proc.returncode == 0
    assert not (workspace / "deliverables/result_tables.json").exists()
