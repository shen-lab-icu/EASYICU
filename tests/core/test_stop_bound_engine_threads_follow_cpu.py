"""Stop-bound engine threads follow the CPU, not the memory tier (0.1.5 gate, 11-25).

A 9,216 MiB default budget (75% of a 12 GiB machine) gave app-path eICU vitals
two engine threads; it used 1.9 of 4 cores and did not finish in 15,944 s. The
single-worker tier (a real 8 GiB OOM) keeps one thread.
"""

from __future__ import annotations

import pytest

from easyicu.api import extraction as api
from easyicu.runtime import parallel_config


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("EASYICU_PARALLEL_MAX_WORKERS", "EASYICU_ARROW_THREADS", "EASYICU_DUCKDB_THREADS",
                "EASYICU_WIDE_COLUMN_BATCH_SIZE"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize(
    ("budget", "cpus", "max_workers", "threads"),
    [
        (8192, 8, None, 1),     # single-worker tier: one thread
        (9216, 8, None, 4),     # the C167 default on a 12 GiB machine
        (9216, 4, None, 4),
        (9216, 2, None, 2),     # never more threads than CPUs
        (12288, 8, None, 4),
        (9216, 8, 2, 2),        # an explicit max_workers still bounds threads
    ],
)
def test_stop_bound_threads(monkeypatch, budget, cpus, max_workers, threads):
    monkeypatch.setattr(parallel_config, "get_cpu_count", lambda: cpus)
    limits = api._resource_budget_execution_limits(budget, max_workers=max_workers, stop_bound=True)
    assert limits["parallel_max_workers"] == 1
    assert (limits["arrow_threads"], limits["duckdb_threads"]) == (threads, threads)
    assert limits["reason"] == f"stop_bound_single_worker_engine_threads={threads}"


def test_ordinary_modules_are_unchanged(monkeypatch):
    monkeypatch.setattr(parallel_config, "get_cpu_count", lambda: 8)
    limits = api._resource_budget_execution_limits(9216, stop_bound=False)
    assert (limits["parallel_max_workers"], limits["arrow_threads"], limits["duckdb_threads"]) == (2, 2, 2)
