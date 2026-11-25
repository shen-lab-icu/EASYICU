"""Server stream plans and a guarded synthetic extraction under taskset."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


def _plan(tier, memory_mb):
    from easyicu.api import extraction

    legacy = extraction.plan_extraction_resources(
        "synthetic", ["synthetic_signal"], 24_000, available_memory_mb=memory_mb,
    )
    plan, concurrency = extraction._plan_server_stream_batches(
        "synthetic", "synthetic_signal", 24_000, legacy,
        tier=tier, usable_cores=16, worker_limit=16, threshold_mb=memory_mb * 0.84,
    )
    return legacy, plan, concurrency


def test_ample_memory_plans_two_waves():
    legacy, plan, concurrency = _plan("server", 128 * 1024)
    assert concurrency["planned_batches"] >= 2 * concurrency["workers"], "worker pool has fewer than two waves"
    assert concurrency["expected_concurrency"] == concurrency["workers"] > 1
    assert concurrency["usable_cores"] == 16
    assert concurrency["limiting_factor"] == "cores"
    assert plan.batch_size <= legacy.batch_size
    assert plan.planned_peak_rss_mb <= legacy.available_memory_mb * 0.84


def test_memory_limited_plan_preserves_the_safe_batch_boundary():
    legacy, plan, concurrency = _plan("server", 4 * 1024)
    assert plan.batch_size == legacy.batch_size
    assert concurrency["workers"] == 1
    assert concurrency["limiting_factor"] == "memory", "the stop line could not fund another batch worker"


@pytest.mark.parametrize("tier", ("limited", "standard", "workstation"))
def test_non_server_tiers_preserve_the_base_plan(tier):
    legacy, plan, concurrency = _plan(tier, 24 * 1024)
    assert legacy == plan
    assert legacy.batch_size == 24_000
    assert concurrency is None


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") or shutil.which("taskset") is None,
    reason="requires Linux taskset",
)
def test_guarded_server_receipt_and_published_bytes(tmp_path):
    from easyicu.runtime.parallel_config import get_cpu_count

    if get_cpu_count() < 8:
        pytest.skip("requires eight usable CPUs")
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))[:8]))
    harness = os.environ.get("RUN_WW3_GUARD")
    python_path = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    env = {
        **os.environ,
        "RUN_WW3_GUARD": "0",
        "PYTHONPATH": os.pathsep.join(path for path in python_path if path != harness),
        "EASYICU_HOME": str(tmp_path),
        "EASYICU_DUCKDB_TEMP_DIR": str(tmp_path),
        "EASYICU_MP_START_METHOD": "spawn",
        "EASYICU_PARALLEL_MAX_WORKERS": "8",
        "EASYICU_ARROW_THREADS": "2",
        "EASYICU_DUCKDB_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "ARROW_IO_THREADS": "1",
    }
    metrics = {}
    for mode in ("server", "serial"):
        destination = tmp_path / mode
        destination.mkdir()
        completed = subprocess.run(
            ["taskset", "-c", cpus, sys.executable, __file__, str(destination), mode],
            env=env, capture_output=True, check=False,
        )
        assert completed.returncode == 0, "guarded synthetic extraction failed"
        metrics[mode] = json.loads((destination / "metrics.json").read_text())

    server, serial = metrics["server"], metrics["serial"]
    required = {
        "expected_concurrency", "planned_batches", "workers", "usable_cores",
        "limiting_factor", "observed_concurrency",
    }
    assert required <= server["plan"].keys(), "missing concurrency receipt fields"
    assert server["plan"]["usable_cores"] == 8
    assert server["run_observed_concurrency"] >= 1.3
    assert abs(server["run_observed_concurrency"] - server["whole_run_cpu"]) <= 0.2
    assert server["plan"]["observed_concurrency"] > serial["whole_run_cpu"] + 0.2
    assert server["rows_equal"] and serial["rows_equal"]
    assert server["sidecar_matches"]
    assert server["sha256"] == serial["sha256"], "published bytes depend on batch concurrency"


def _cpu_seconds():
    import resource

    usage = (resource.getrusage(kind) for kind in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return sum(item.ru_utime + item.ru_stime for item in usage)


def _synthetic_read(_loader, *, module_name, load_kwargs):
    import pandas as pd

    (key, stays), = load_kwargs["patient_ids"].items()
    values = [
        hashlib.pbkdf2_hmac("sha256", b"synthetic", stay.to_bytes(4, "big"), 120_000)[0]
        for stay in stays
    ]
    return pd.DataFrame({key: stays, "charttime": 0.0, "synthetic_signal": values})


def _run_synthetic(directory, mode):
    import time

    import pyarrow.parquet as pq

    from easyicu.api import extraction
    from easyicu.synthetic_sources import generate_source

    source, output = directory / "source", directory / "output"
    n_stays = 600
    generate_source(source, "hirid", stays=n_stays)
    os.environ["EASYICU_OVERRIDE_MEMORY_GB"] = "64" if mode == "server" else "32"
    cpu_start, start = _cpu_seconds(), time.perf_counter()
    result = extraction.extract_database(
        "hirid", data_path=source, output_dir=output, modules=["synthetic_signal"],
        patient_ids={"patientid": list(range(1, n_stays + 1))},
        resource_budget_mb=64 * 1024, verbose=False,
    )
    elapsed = time.perf_counter() - start
    guard = result["rss_guard"]["synthetic_signal"]
    module_manifest = json.loads((output / "synthetic_signal.manifest.json").read_bytes())
    published = output / "synthetic_signal.parquet"
    (directory / "metrics.json").write_text(json.dumps({
        "plan": {key: guard[key] for key in (
            "workers", "usable_cores", "expected_concurrency", "planned_batches",
            "limiting_factor", "observed_concurrency",
        ) if key in guard},
        "executed_batches": guard["executed_batch_count"],
        "wall_seconds": round(elapsed, 1),
        "peak_mib": guard["process_tree_peak_rss_mb"],
        "whole_run_cpu": round((_cpu_seconds() - cpu_start) / elapsed, 1),
        "run_observed_concurrency": result.get("observed_concurrency"),
        "sidecar_matches": module_manifest["rss_guard"] == guard,
        "rows_equal": pq.ParquetFile(published).metadata.num_rows == n_stays,
        "sha256": hashlib.sha256(published.read_bytes()).hexdigest(),
    }))


def _fake_module():
    from easyicu.api import extraction

    original_size = extraction._resolve_stream_batch_size

    def size(database, total, requested_batch_size=None, **kwargs):
        if kwargs.get("modules") == ("synthetic_signal",):
            return min(total, requested_batch_size or total // 4)
        return original_size(database, total, requested_batch_size, **kwargs)

    def publish(*, output_dir, **_kwargs):
        output = Path(output_dir)
        extraction._canonicalise_native_export_row_order(
            output / "synthetic_signal.parquet", module="synthetic_signal",
        )
        (output / "_manifest.json").write_text("{}")
        return {}

    extraction.EXTRACT_MODULES["synthetic_signal"] = ["synthetic_signal"]
    extraction._ISOLATED_STREAM_BATCH_TARGETS |= {("hirid", "synthetic_signal")}
    extraction._load_module_concepts = _synthetic_read
    extraction._resolve_stream_batch_size = size
    extraction._publish_native_export_v2 = publish


# Spawn reimports the driver before loading its target. Apply the same
# synthetic producer registration in the coordinator and in each batch child.
if __name__ in {"__main__", "__mp_main__"}:
    _fake_module()

if __name__ == "__main__":
    _run_synthetic(Path(sys.argv[1]), sys.argv[2])
