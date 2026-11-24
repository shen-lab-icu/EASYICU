"""Synthetic procfs and cgroup accounting for the extraction RSS guard."""

import os
import sys

import pytest

from easyicu.api import extraction as api


class _Worker:
    pid = 602
    exitcode = None

    def __init__(self, polls=1):
        self.polls = polls

    def join(self, timeout=None):
        self.polls -= 1
        if self.polls <= 0:
            self.exitcode = 0


def _write_process(procfs, pid, resident_mib, children_by_thread):
    process = procfs / str(pid)
    for thread, children in children_by_thread.items():
        thread_dir = process / "task" / str(thread)
        thread_dir.mkdir(parents=True)
        (thread_dir / "children").write_text(" ".join(map(str, children)))
    (process / "statm").write_text(f"0 {resident_mib * 256} 0 0 0 0 0\n")


@pytest.fixture
def fake_procfs(tmp_path, monkeypatch):
    procfs = tmp_path / "proc"
    cgroup_root = tmp_path / "cgroup"
    (procfs / "self").mkdir(parents=True)
    monkeypatch.setattr(api, "_PROCFS_ROOT", procfs, raising=False)
    monkeypatch.setattr(api, "_CGROUP_V2_ROOT", cgroup_root, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sysconf", lambda name: 4096, raising=False)
    return procfs, cgroup_root


def test_one_snapshot_per_poll_includes_thread_children_and_worker_subtree(fake_procfs, monkeypatch):
    procfs, _ = fake_procfs
    caller = os.getpid()
    worker = _Worker(polls=2)
    _write_process(procfs, caller, 40, {caller: [604, 605], 606: [worker.pid, 604]})
    _write_process(procfs, worker.pid, 50, {worker.pid: [603]})
    _write_process(procfs, 603, 20, {603: []})
    _write_process(procfs, 604, 15, {604: []})
    # One child has already exited before its procfs directory is read.

    snapshots = []
    read = getattr(api, "_process_tree_snapshot", None)

    def count_snapshot(root_pid):
        snapshots.append(root_pid)
        return read(root_pid)

    monkeypatch.setattr(api, "_process_tree_snapshot", count_snapshot, raising=False)
    tripped, sample = api._join_extraction_worker(worker, 1_000)

    assert snapshots == [caller, caller]
    assert not tripped
    assert sample["process_tree_rss_mb"] == sample["process_tree_peak_rss_mb"] == 125
    assert sample["parent_rss_mb"] == 40
    assert sample["worker_tree_rss_mb"] == 70


def test_cgroup_current_and_peak_share_the_tree_poll(fake_procfs, monkeypatch):
    procfs, cgroup_root = fake_procfs
    caller = os.getpid()
    worker = _Worker()
    _write_process(procfs, caller, 8, {caller: [worker.pid]})
    _write_process(procfs, worker.pid, 2, {worker.pid: []})
    (procfs / "self" / "cgroup").write_text("0::/jobs/caller\n")
    cgroup = cgroup_root / "jobs" / "caller"
    cgroup.mkdir(parents=True)
    (cgroup / "memory.current").write_text(str(200 * 1024**2))
    (cgroup / "memory.peak").write_text(str(240 * 1024**2))
    monkeypatch.setattr(api, "_stop_extraction_worker_tree", lambda proc: None)

    tripped, sample = api._join_extraction_worker(worker, 100)

    assert sample.get("cgroup_memory_current_mb") == 200
    assert sample["cgroup_memory_peak_mb"] == 240
    assert "cgroup_memory_unavailable_reason" not in sample
    assert sample["process_tree_rss_mb"] == 10
    assert not tripped


def test_unreadable_cgroup_current_keeps_rss_and_reports_reason(fake_procfs):
    procfs, _ = fake_procfs
    caller = os.getpid()
    worker = _Worker()
    _write_process(procfs, caller, 35, {caller: [worker.pid]})
    _write_process(procfs, worker.pid, 15, {worker.pid: []})
    (procfs / "self" / "cgroup").write_text("0::/jobs/missing\n")

    tripped, sample = api._join_extraction_worker(worker, 1_000)

    assert sample.get("cgroup_memory_unavailable_reason") == "cgroup_memory_current_unreadable"
    assert sample["cgroup_memory_current_mb"] is None
    assert sample["cgroup_memory_peak_mb"] is None
    assert sample["process_tree_rss_mb"] == 50
    assert not tripped
