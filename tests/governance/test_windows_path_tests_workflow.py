"""Keep the native Windows filesystem checks in the trial and PR gates."""

import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/windows_path_tests.yml"
SUITE = "tests/windows_path_suite.txt"


def test_windows_path_workflow_only_runs_on_branch_events():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert workflow["on"] == {
        "push": {"branches": ["trial/**"]},
        "pull_request": {"branches": ["main", "s732/**", "train*"]},
        "workflow_dispatch": None,
    }
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow["jobs"]) == {"path-tests"}
    job = workflow["jobs"]["path-tests"]
    assert job["if"] == "${{ !startsWith(github.ref, 'refs/tags/') }}"
    assert job["runs-on"] == "windows-latest"


def test_windows_pytest_reads_an_explicit_suite_with_the_data_root_resolver():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["path-tests"]["steps"]
    run = next(step["run"] for step in steps if step["name"] == "Run filesystem portability tests")
    commands = run.splitlines()
    assert commands[0] == (
        f"$suite = Get-Content -LiteralPath {SUITE} | Where-Object {{ $_ -match '\\S' }}"
    )
    assert "python -m pytest -q -rs --basetemp $baseTemp @suite" in commands

    entries = (ROOT / SUITE).read_text(encoding="utf-8").splitlines()
    assert "tests/webserver/test_data_root_resolver.py" in entries
    assert len(entries) == len(set(entries))
    for entry in entries:
        assert re.fullmatch(r"tests/(?:\w+/)*test_\w+\.py", entry)
        assert (ROOT / entry).is_file()
