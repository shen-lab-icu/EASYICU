"""DuckDB batch engines must respect the worker's limit from creation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest


@pytest.mark.skipif(not Path('/proc/self/task').is_dir(), reason='Linux thread sampling')
def test_streamed_batches_bound_engine_startup_threads(tmp_path):
    env = os.environ.copy()
    env.update({
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '64',
        'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'EASYICU_DUCKDB_TEMP_DIR': str(tmp_path),
        'EASYICU_HOME': str(tmp_path),
    })
    proc = subprocess.run(
        [sys.executable, __file__, str(tmp_path)], env=env,
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, 'synthetic worker failed'
    receipt = json.loads((tmp_path / 'thread_receipt.json').read_text())
    assert receipt['all_batches_bounded'], 'a batch exceeded the worker thread bound'
    assert receipt['bytes_correct'], 'synthetic query output changed'
    assert receipt['engine_settings_correct'], 'an engine ignored the worker budget'
    assert receipt['arrow_settings_correct'], 'Arrow ignored the worker thread budget'


def _worker(directory):
    from easyicu.api.extraction import _extract_worker_env_setup, _release_stream_batch_memory
    from easyicu.datasource import _get_duckdb_connection
    from easyicu.runtime import duckdb_spill
    import pyarrow as pa
    import duckdb

    # The guarded interpreter can initialize its own global engine on import.
    # Isolate the per-connection pool that each streamed batch actually owns.
    duckdb.execute("SET threads=1")
    os.environ.pop("EASYICU_DUCKDB_THREADS", None)
    os.environ.pop("EASYICU_ARROW_THREADS", None)
    _extract_worker_env_setup(str(directory), 12288, max_workers=4, stop_bound=True)
    limit = int(os.environ['EASYICU_DUCKDB_THREADS'])
    arrow_limit = int(os.environ['EASYICU_ARROW_THREADS'])
    arrow_correct = pa.cpu_count() == arrow_limit and pa.io_thread_count() == arrow_limit
    engine_correct = True
    peaks = []
    peak_names = {}
    batch_names = []
    running = True
    peak = 0

    def sample():
        nonlocal peak, peak_names
        task_dir = Path('/proc/self/task')
        while running:
            tasks = list(task_dir.iterdir())
            if len(tasks) > peak:
                peak = len(tasks)
                # Collect names only; thread IDs never leave this process.
                names = {}
                for task in tasks:
                    try:
                        name = (task / 'comm').read_text().strip()
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    names[name] = names.get(name, 0) + 1
                peak_names = names
            time.sleep(0.0005)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    pieces = []
    for _ in range(12):
        peak = 0
        conn = _get_duckdb_connection()
        result = conn.execute('SELECT sum(x) FROM range(10000) AS t(x)').fetchone()[0]
        settings = conn.execute("SELECT current_setting('threads'), current_setting('memory_limit')").fetchone()
        pieces.append(f'{result}\n'.encode())
        _release_stream_batch_memory(pa, trim_native_allocator=False)
        with duckdb_spill.connection() as other:
            other_settings = other.execute("SELECT current_setting('threads'), current_setting('memory_limit')").fetchone()
        engine_correct = engine_correct and settings == other_settings and settings[0] == limit
        peaks.append(peak)
        batch_names.append({name: round(count / 10) * 10 if count >= 10 else "<10"
                            for name, count in peak_names.items()})
    running = False
    monitor.join()
    output = b''.join(pieces)
    (directory / 'synthetic.bin').write_bytes(output)
    receipt = {
        'all_batches_bounded': all(count <= 4 * limit + 20 for count in peaks),
        'bytes_correct': output == b'49995000\n' * 12,
        'engine_settings_correct': engine_correct,
        'arrow_settings_correct': arrow_correct,
        'batch_peaks_rounded': [round(count / 10) * 10 if count >= 10 else '<10' for count in peaks],
        'batch_thread_names_rounded': batch_names,
    }
    (directory / 'thread_receipt.json').write_text(json.dumps(receipt))


if __name__ == '__main__':
    _worker(Path(sys.argv[1]))
