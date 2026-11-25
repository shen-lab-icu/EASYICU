"""Measure a guarded extraction worker from spawn through process exit."""

from collections import Counter
from functools import partial
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest


_BATCHES = 12
_THREAD_ALLOWANCE = 10  # Idle Arrow I/O, BLAS, allocator and monitor threads.
_CPU_TOLERANCE = 0.3  # Additional cores allowed for short I/O/CPU overlap on CI.
_NATIVE_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "ARROW_IO_THREADS",
)
_IMPORTED_ENV = {name: os.environ.get(name) for name in _NATIVE_ENV}


@pytest.mark.skipif(not Path("/proc/self/task").is_dir(), reason="requires Linux procfs")
@pytest.mark.parametrize("threads", (1, 4))
def test_guarded_worker_pool_and_cpu_bounds(tmp_path, threads):
    # The #742 workers run without the harness's sitecustomize. Use only
    # synthetic data and measure this subprocess under the product RSS guard.
    harness = os.environ.get("RUN_WW3_GUARD")
    python_path = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    env = {
        **os.environ,
        **dict.fromkeys(_NATIVE_ENV, "32"),
        "RUN_WW3_GUARD": "0",
        "PYTHONPATH": os.pathsep.join(entry for entry in python_path if entry != harness),
        "EASYICU_HOME": str(tmp_path),
        "EASYICU_DUCKDB_TEMP_DIR": str(tmp_path),
        "EASYICU_MP_START_METHOD": "spawn",
        "EASYICU_PARALLEL_MAX_WORKERS": "1",
        "EASYICU_ARROW_THREADS": str(threads),
        "EASYICU_DUCKDB_THREADS": str(threads),
    }
    completed = subprocess.run(
        [sys.executable, __file__, str(tmp_path), str(threads)],
        env=env, capture_output=True, check=False,
    )
    assert completed.returncode == 0, "synthetic guarded extraction failed"
    receipt = json.loads((tmp_path / "worker-receipt.json").read_text())
    assert receipt["harness_hook_absent"], "the test harness configured the default pool"
    assert receipt["startup_default_bounded"], "DuckDB initialized an oversized default pool"
    assert receipt["startup_env_correct"], "a native thread limit was missing before worker imports"
    assert receipt["engine_settings_correct"], "DuckDB or Arrow ignored the worker thread limit"
    assert receipt["batch_coverage"], "thread sampler missed synthetic batches"
    assert receipt["process_threads_bounded"], "a process exceeded its thread allowance"
    assert receipt["affinity_bounded"], "the worker could run on more CPUs than its budget"
    assert receipt["tree_cpu_bounded"], "process-tree CPU exceeded the worker budget"
    assert receipt["bytes_correct"], "synthetic extraction bytes changed"


def _cpu_seconds():
    import resource

    usages = (resource.getrusage(kind) for kind in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return sum(usage.ru_utime + usage.ru_stime for usage in usages)


def _thread_counts_by_name():
    counts = Counter()
    for task in Path("/proc/self/task").iterdir():
        try:
            counts[(task / "comm").read_text().strip()] += 1
        except (FileNotFoundError, ProcessLookupError):
            continue
    return {name: round(count / 10) * 10 for name, count in counts.items() if count >= 10}


def _batch_work_at(sample_dir, threads, _planned_size, directory):
    return _batch_work(sample_dir, threads, directory)


def _batch_work(sample_dir, threads, directory):
    import duckdb
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from easyicu.api.extraction import _release_stream_batch_memory
    from easyicu.datasource import _get_duckdb_connection

    default = duckdb.default_connection()
    startup_default_bounded = default.execute("SELECT current_setting('threads')").fetchone() == (1,)
    startup_names = _thread_counts_by_name()
    startup_env_correct = all(value == str(threads) for value in _IMPORTED_ENV.values())
    engine_settings_correct = pa.cpu_count() == pa.io_thread_count() == threads
    source = directory / "synthetic.parquet"
    pq.write_table(pa.table({"signal": np.arange(1_000_000, dtype=np.int64)}), source,
                   row_group_size=65_536)
    matrix = np.ones((512, 512))
    pieces = []
    batch_cpu = []
    with (sample_dir / "batch").open("wb", buffering=0) as phase:
        for index in range(_BATCHES):
            phase.seek(0)
            phase.write(bytes([index + 1]))
            start = time.perf_counter()
            cpu_start = _cpu_seconds()
            conn = _get_duckdb_connection()
            engine_settings_correct &= (
                conn.execute("SELECT current_setting('threads')").fetchone() == (threads,)
            )
            result = conn.execute(
                "SELECT sum(signal + ?) FROM read_parquet(?)",
                [index, str(source)],
            ).fetchone()[0]
            frame = pq.read_table(source, use_threads=True).to_pandas()
            pieces.append(f"{result},{frame.signal.sum()},{int((matrix @ matrix)[0, 0])}\n")
            del frame
            _release_stream_batch_memory(pa, trim_native_allocator=False)
            batch_cpu.append(round((_cpu_seconds() - cpu_start) / (time.perf_counter() - start), 2))
    (directory / "synthetic.csv").write_bytes("".join(pieces).encode())
    return {
        "harness_hook_absent": "duckdb_threads_hook" not in sys.modules,
        "affinity_bounded": len(os.sched_getaffinity(0)) <= threads,
        "startup_names_rounded": startup_names,
        "startup_default_bounded": startup_default_bounded,
        "startup_env_correct": startup_env_correct,
        "engine_settings_correct": engine_settings_correct,
        "batch_cpu_cores": batch_cpu,
    }


def _tree_thread_peak(pid):
    peak = 0
    pending = [pid]
    for child in pending:
        proc = Path("/proc") / str(child)
        try:
            status = (proc / "status").read_text().splitlines()
            threads = next(int(line.split()[1]) for line in status if line.startswith("Threads:"))
            peak = max(peak, threads)
            children = proc / "task" / str(child) / "children"
            pending.extend(int(pid) for pid in children.read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
    return peak


def _run(directory, threads):
    import resource
    from threading import Event, Thread
    from types import SimpleNamespace
    from unittest.mock import patch

    from easyicu.api import extraction

    peaks = [0] * (_BATCHES + 1)
    real_join = extraction._join_extraction_worker

    def measured_join(proc, threshold, **kwargs):
        finished = Event()

        def sample():
            phase = directory / "batch"
            while not finished.is_set():
                try:
                    phase_number = phase.read_bytes()[0]
                except (FileNotFoundError, IndexError):
                    phase_number = 0
                peaks[phase_number] = max(peaks[phase_number], _tree_thread_peak(proc.pid))
                finished.wait(0.002)

        monitor = Thread(target=sample)
        monitor.start()
        try:
            return real_join(proc, threshold, **kwargs)
        finally:
            finished.set()
            monitor.join()

    def publish(worker_dir, _):
        shutil.copyfile(worker_dir / "synthetic.csv", directory / "synthetic.csv")

    # The guarded run may plan a different batch size; the thread count under test is fixed here.
    operation = partial(_batch_work_at, directory, threads)
    with patch.object(extraction, "_join_extraction_worker", measured_join), patch.object(
        extraction, "_stop_bound_execution", return_value=True
    ):
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter()
        receipt, _ = extraction.run_guarded_extraction(
            operation, database="synthetic", module="synthetic_worker",
            cohort_size=1, batch_size=threads, budget=SimpleNamespace(budget_mb=12_288, planning_available_mb=12_288),
            data_path=str(directory), publish=publish,
        )
        elapsed = time.perf_counter() - start
        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (usage_after.ru_utime + usage_after.ru_stime
           - usage_before.ru_utime - usage_before.ru_stime) / elapsed
    source_sum = (1_000_000 - 1) * 1_000_000 // 2
    expected = "".join(
        f"{source_sum + i * 1_000_000},{source_sum},512\n" for i in range(_BATCHES)
    ).encode()
    receipt.update(
        batch_coverage=all(peaks),
        process_threads_bounded=max(peaks) <= threads + _THREAD_ALLOWANCE,
        tree_cpu_bounded=cpu <= threads + _CPU_TOLERANCE,
        bytes_correct=(directory / "synthetic.csv").read_bytes() == expected,
        whole_cpu_cores=round(cpu, 2),
        peak_threads_rounded=["<10" if count < 10 else round(count / 10) * 10 for count in peaks],
    )
    (directory / "worker-receipt.json").write_text(json.dumps(receipt))


if __name__ == "__main__":
    _run(Path(sys.argv[1]), int(sys.argv[2]))
