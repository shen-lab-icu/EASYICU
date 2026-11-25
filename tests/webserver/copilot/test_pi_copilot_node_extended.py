"""Additional Node harness modes used by the pi-engine tests."""

import shutil
import subprocess

import pytest

from tests.support.node import run_node


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    return node


def test_node_module_can_read_standard_input() -> None:
    script = "let s='';process.stdin.on('data',c=>s+=c).on('end',()=>process.stdout.write(s));"
    result = run_node(_node(), script, module=True, stdin_data="synthetic input", check=True)
    assert result.stdout == "synthetic input"


def test_node_can_run_in_background(tmp_path) -> None:
    script = tmp_path / "cli.cjs"
    script.write_text("process.exit(0);", encoding="utf-8")
    proc = run_node(_node(), str(script), script_file=True, background=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.wait(timeout=30) == 0


def test_node_can_execute_a_script_file_with_cli_arguments(tmp_path) -> None:
    script = tmp_path / "cli.cjs"
    script.write_text("process.stdout.write(JSON.stringify(process.argv.slice(2)));", encoding="utf-8")
    result = run_node(_node(), str(script), "-p", "-e", script_file=True, check=True)
    assert result.stdout == '["-p","-e"]'
