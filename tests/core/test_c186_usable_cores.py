"""Process affinity and Linux CPU quotas bound EasyICU's native pools."""

import ast
import os
from pathlib import Path

import pytest

from easyicu.runtime import parallel_config


@pytest.fixture
def machine(monkeypatch, tmp_path):
    root = tmp_path / "cgroup"
    root.mkdir()
    membership = tmp_path / "self-cgroup"
    membership.write_text("0::/team/job\n")
    monkeypatch.setattr(parallel_config, "_CPU_CGROUP_ROOT", root, raising=False)
    monkeypatch.setattr(parallel_config, "_CPU_CGROUP_MEMBERSHIP", membership, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 256)
    return root, membership


def _put(root, relative, content):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def test_affinity_precedes_host_count(machine):
    assert parallel_config.get_cpu_count() == 16, "worker sizing ignored affinity"


def test_missing_affinity_uses_host_count_then_quota(machine, monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    _put(machine[0], "team/job/cpu.max", "800000 100000\n")
    assert parallel_config.get_cpu_count() == 8, "fallback skipped the quota"


@pytest.mark.parametrize(("quota", "expected"), [
    ("800000 100000", 8), ("250001 100000", 3), ("1 100000", 1), ("max 100000", 16),
])
def test_v2_quota(machine, quota, expected):
    _put(machine[0], "team/job/cpu.max", quota)
    assert parallel_config.get_cpu_count() == expected, "worker sizing ignored cpu.max"


def test_tightest_v2_ancestor(machine):
    root, _ = machine
    _put(root, "team/job/cpu.max", "max 100000")
    _put(root, "team/cpu.max", "800000 100000")
    _put(root, "cpu.max", "400000 100000")
    assert parallel_config.get_cpu_count() == 4, "worker sizing skipped an ancestor"


def test_unreadable_quota_uses_affinity(machine):
    (machine[0] / "cpu.max").mkdir()
    assert parallel_config.get_cpu_count() == 16, "unreadable quota changed affinity"


def test_v1_cpu_quota(machine):
    root, membership = machine
    membership.write_text("3:cpu,cpuacct:/team/job\n")
    for path, quota in (("team/job", "-1"), ("team", "700001")):
        _put(root, f"cpu,cpuacct/{path}/cpu.cfs_quota_us", quota)
        _put(root, f"cpu,cpuacct/{path}/cpu.cfs_period_us", "100000")
    assert parallel_config.get_cpu_count() == 8, "worker sizing ignored the v1 quota"


def test_host_cpu_count_has_one_sizing_owner():
    root = Path(__file__).resolve().parents[2]
    sources = (root / "src" / "easyicu", root / "tools")
    prohibited = {"os", "multiprocessing", "psutil"}
    owner = "src/easyicu/runtime/parallel_config.py"
    violations = []
    for file in sorted(file for source in sources for file in source.rglob("*.py")):
        relative = file.relative_to(root).as_posix()
        if relative == owner:
            continue
        nodes = list(ast.walk(ast.parse(file.read_bytes(), filename=relative)))
        modules = {
            alias.asname or alias.name
            for node in nodes if isinstance(node, ast.Import)
            for alias in node.names if alias.name in prohibited
        }
        functions = {
            alias.asname or alias.name
            for node in nodes if isinstance(node, ast.ImportFrom) and node.module in prohibited
            for alias in node.names if alias.name == "cpu_count"
        }
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (isinstance(func, ast.Name) and func.id in functions) or (
                isinstance(func, ast.Attribute) and func.attr == "cpu_count"
                and isinstance(func.value, ast.Name) and func.value.id in modules
            ):
                violations.append(f"{relative}:{node.lineno}")
    assert not violations, f"host CPU counts bypass the sizing owner: {violations}"
