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


def test_windows_pytest_reads_an_explicit_suite_with_the_required_path_owners():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["path-tests"]["steps"]
    run = next(step["run"] for step in steps if step["name"] == "Run filesystem portability tests")
    commands = run.splitlines()
    assert commands[0] == (
        f"$suite = Get-Content -LiteralPath {SUITE} | Where-Object {{ $_ -match '\\S' }}"
    )
    assert "python -m pytest -q -rs --basetemp $baseTemp @suite" in commands

    entries = (ROOT / SUITE).read_text(encoding="utf-8").splitlines()
    required = {
        "tests/core/test_conversion_manifest_posix_paths.py",
        "tests/core/test_converter_symlinked_sources.py",
        "tests/core/test_export_member_integrity.py",
        "tests/core/test_platform_native.py",
        "tests/research_agent/core/test_resolved_input_path_root_preflight.py",
        "tests/research_agent/core/test_typed_input_binding.py",
        "tests/webserver/copilot/test_pi_copilot_workspace.py",
        "tests/webserver/copilot/test_pi_host_lifecycle_and_projection.py",
        "tests/webserver/copilot/test_workspace_read_projection.py",
        "tests/webserver/test_a_cancelled_conversion_stays_partial_after_rescan.py",
        "tests/webserver/test_data_root_resolver.py",
        "tests/webserver/test_hosted_instance_paths.py",
        "tests/webserver/test_web_export_auxiliary_integrity.py"
        "::test_member_refusal_never_exposes_an_absolute_coordinate",
        "tests/webserver/test_webserver_export_download.py"
        "::test_registered_export_bundle_rejects_manifest_traversal",
    }
    assert required <= set(entries)
    assert len(entries) == len(set(entries))
    for entry in entries:
        assert re.fullmatch(r"tests/(?:\w+/)*test_\w+\.py(?:::test_\w+)?", entry)
        assert (ROOT / entry.partition("::")[0]).is_file()
