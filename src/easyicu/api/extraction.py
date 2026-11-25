"""Full-database extraction services.

This module owns worker isolation, bounds enforcement, grouped extraction, and
native-v2 export publication. The public API module only re-exports the stable
entry points.
"""

from __future__ import annotations

from easyicu.runtime import duckdb_spill
import logging

import os
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from threading import RLock, get_native_id
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Sequence, Union

import pandas as pd

from ..base import BaseICULoader, detect_database_type, get_default_data_path
from ..export_publication import begin_native_export, finish_native_export
from ..source_bounds import (
    accounting as source_bounds_accounting,
    bounds_scope,
    bounds_totals,
    merge_bounds_drops,
    public_bounds,
    strip_private_ledgers,
)
from ..concept.availability_signal import TypedAbsenceSink
from ..concept.catalog import (
    CONCEPT_GROUPS_INTERNAL,
    FIRST_IN_HOSP_FROZEN,
    OPT_IN_MODULE_CONCEPTS,
    PAO2_ARTERIAL_HOURLY_MIN,
    STAY_GRAIN_SUPPORT_MODULES,
    STAY_LEVEL_SUPPORT_MODULES,
    SUPPORT_MODULE_FIELDS,
    SUPPORT_MODULE_UNITS,
    THESIS_SUPPORT_MODULES,
)
from ..concept.minute_resolution import (
    SUBHOUR_MODULE_INTERVALS,
    SubhourSelectionError,
    resolution_summary,
    select_subhour_concepts,
    subhour_load_options,
    subhour_module_coverage,
)
from ..concept.merge_time_index import merge_fill_scope
from ..concept.native_events import NATIVE_EVENT_MODULES
from ..config import DATABASE_ID_CONFIG
from ..resources import load_dictionary
from ..runtime.memory_manager import ExtractionMemoryBudget, resolve_extraction_memory_budget
from ..utils.death_time_semantics import (
    DEATH_STATUS,
    DEATH_TIME_COMPANION,
    NATIVE_EXPORT_DEATH_TIME_SEMANTICS as _NATIVE_EXPORT_DEATH_TIME_SEMANTICS,
    native_export_death_time_semantics,
)
from ..scores.sofa2_aggregate import (
    SOFA2_ALL_COMPONENTS_MISSING,
    SOFA2_COMPONENT_NAMES,
    sofa2_total_structurally_supported,
    with_sofa2_missingness_flag,
)
from .cohort import get_all_patient_ids_impl
from .derivation_context import (
    SepsisContextRecorder,
    seal_context,
    transfer_context,
    validate_derivation_manifest,
)
from .concepts import (
    _concepts_need_sofa2,
    _normalize_patient_ids_for_db,
    _sample_patient_ids,
)

if TYPE_CHECKING:
    from ..concept.thesis_support import FrozenReleaseParameter, PinnedModuleInput


def _get_all_patient_ids(
    data_path: Union[str, Path],
    database: Optional[str] = None,
    max_patients: Optional[int] = None,
) -> tuple[List, str]:
    """Resolve extraction IDs through the fail-closed cohort service."""
    return get_all_patient_ids_impl(
        data_path,
        database_id_config=DATABASE_ID_CONFIG,
        detect_database_type_fn=detect_database_type,
        base_loader_cls=BaseICULoader,
        sample_patient_ids_fn=_sample_patient_ids,
        database=database,
        max_patients=max_patients,
    )


# ============================================================================

logger = logging.getLogger(__name__)
# 全库提取 API — 按模块子进程隔离与实测内存自适应
# ============================================================================

# Module definitions are derived from the shared web/export catalog so the
# public extract_database() API cannot drift from the 20-module full export.
EXTRACT_MODULES: Dict[str, List[str]] = {
    module: list(concepts) for module, concepts in CONCEPT_GROUPS_INTERNAL.items()
}

# Fast-to-slow preferred order. Unknown future modules are appended below.
_PREFERRED_EXTRACT_MODULE_ORDER: List[str] = [
    "vitals",
    "demographics",
    "outcome",
    "blood_gas",
    "chemistry",
    "hematology",
    "renal_urine_chem",
    "ventilator",
    "respiratory",
    "vasopressors",
    "medications",
    "neurological",
    "renal",
    "circulatory",
    "other_scores",
    "sepsis_shared",
    "sofa1_score",
    "sofa2_score",
    "sepsis3_sofa1",
    "sepsis3_sofa2",
]
EXTRACT_MODULE_ORDER: List[str] = [
    module for module in _PREFERRED_EXTRACT_MODULE_ORDER if module in EXTRACT_MODULES
] + [
    module
    for module in EXTRACT_MODULES
    if module not in _PREFERRED_EXTRACT_MODULE_ORDER
]

# Explicitly selected modules (owner: concept.catalog.OPT_IN_MODULE_CONCEPTS), registered
# after EXTRACT_MODULE_ORDER is fixed so the default full export never includes them:
# sic_case_landmark (authorized landmark scope), bounds_audit (raw/QC receipts),
# weight_strict (S740), subhour_signals/vent_native/haemo_native (one-minute grid,
# S853/S2RECR/S2HN) and the thesis batch-1 measures (S732).
EXTRACT_MODULES.update({module: list(concepts) for module, concepts in OPT_IN_MODULE_CONCEPTS.items()})
# Native event properties have their own typed schema, outside scalar concepts.
EXTRACT_MODULES.update({module: [] for module in NATIVE_EVENT_MODULES})

# Production cohort boundary used only to admit a calibrated one-shot fast
# path on sufficiently large-memory hosts.  Crossing it always uses streaming.
ONESHOT_MAX_PATIENTS = 150_000

# Streamed export planning is deliberately expressed as a continuous capacity
# model, not a handful of RAM tiers.  ``available`` is memory the OS says can
# be used now, so keep a meaningful reserve for the parent process, Arrow,
# DuckDB, and applications that remain open on a laptop.  The remaining
# working set is converted to stays with a conservative cross-module planning
# coefficient, rounded down, and capped at the production-proven 67k batch.
#
# At 8 GiB available the generic ceiling is 40k stays:
#   available 8192 - reserve 2048 = 6144 MiB
#   floor(6144 / 0.15 / 5000) * 5000 = 40,000
#
# A database-specific release calibration below may select a smaller initial
# pilot when the observed source/score working set is heavier; it is not a
# fixed RAM tier and later batches still adapt from measurement.  Explicit
# ``batch_size`` remains authoritative.
_STREAM_BATCH_RESERVE_FRACTION = 0.25
_STREAM_BATCH_MIN_RESERVE_MB = 2 * 1024
_STREAM_BATCH_MB_PER_STAY = 0.15
_STREAM_BATCH_QUANTUM = 5_000
_STREAM_BATCH_MIN = 5_000
_STREAM_BATCH_MAX = 67_000
_STREAM_BATCH_RETRY_FACTOR = 0.75
_STREAM_BATCH_MAX_RETRIES = 3
# Measured batch profiles below were produced under the formal 8-GiB
# available-memory contract.  Keep the recorded batch at that boundary, then
# spend only memory above the measured envelope on larger batches.  This makes
# 12/16/32/64-GiB hosts progressively faster without turning the 8-GiB
# release boundary into an unmeasured extrapolation.
_MEASURED_BATCH_BASELINE_AVAILABLE_MB = 8 * 1024
# lead-r13 local profile (14-GiB cgroup, 4 cores, product-default 2 workers
# and 2 engine threads): batches scaled linearly from the 8-GiB profiles
# peaked 1.0-1.7x+ above the profile's per-stay cost (eICU circulatory 90k
# 12.4 GiB; eICU sofa2_score 60k and MIMIC-III renal 40k OOM-killed at
# 14 GiB).  Charge every stay twice the profiled cost when scaling.
_SCALED_BATCH_PEAK_FACTOR = 2.0

# ``resource_budget_mb`` is an execution contract, not only a batch-planning
# hint.  Without a worker envelope, an 8-GiB release launched on a large shared
# server still configured the resolver from the host's 1.5-TiB RAM and 384
# CPUs (64 workers, eight Arrow/DuckDB threads and a hundreds-of-GiB cache).
# Keep the derived limits machine-readable and install them inside each fresh
# extraction worker before a loader or DuckDB connection is constructed.
_RESOURCE_BUDGET_AVAILABLE_FRACTION = 0.70
_RESOURCE_BUDGET_LOW_MEMORY_CACHE_MB = 512
_RESOURCE_BUDGET_MAX_DUCKDB_MEMORY_MB = 4 * 1024
_RESOURCE_BUDGET_MAX_ENGINE_THREADS = 8
_RESOURCE_BUDGET_SINGLE_WORKER_TOTAL_GB = 12


def _execution_env_cap(name: str, default: int) -> int:
    try:
        return min(default, max(1, int(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default


def _cpu_execution_limits(
    worker_cap: int,
    *,
    max_workers: Optional[int] = None,
    stop_bound: bool = False,
) -> Dict[str, int]:
    """Clamp a memory tier by explicit worker and per-engine CPU ceilings."""
    # An argument takes precedence over the environment, matching the runtime
    # planner. Neither may raise the memory tier's worker ceiling.
    workers = (min(worker_cap, max(1, int(max_workers))) if max_workers is not None
               else _execution_env_cap("EASYICU_PARALLEL_MAX_WORKERS", worker_cap))
    engine_cap = workers
    if stop_bound:
        from ..runtime.parallel_config import get_cpu_count

        # Engine threads follow the CPU, not the memory tier: a 9,216 MiB
        # default budget (75% of a 12 GiB machine) gave app-path eICU vitals
        # 2 threads, 1.9 of 4 cores, and it did not finish in 15,944 s
        # (dcd79b811, 11-25), while 4 threads at 12,288 finished in 11,735 s.
        # The single-worker tier keeps one thread: a real 8 GiB cgroup run
        # OOM-killed there (see the tier comment in
        # _resource_budget_execution_limits).
        engine_cap = 1 if worker_cap <= 1 else min(get_cpu_count(), 4)
        if max_workers is not None:
            engine_cap = min(engine_cap, int(max_workers))
        workers = 1
    threads = max(1, min(_RESOURCE_BUDGET_MAX_ENGINE_THREADS, engine_cap))
    return {
        "parallel_max_workers": workers,
        "arrow_threads": _execution_env_cap("EASYICU_ARROW_THREADS", threads),
        "duckdb_threads": _execution_env_cap("EASYICU_DUCKDB_THREADS", threads),
    }


def _resource_budget_execution_limits(
    resource_budget_mb: float,
    *,
    max_workers: Optional[int] = None,
    stop_bound: bool = False,
) -> Dict[str, object]:
    """Return memory ceilings clamped by explicit worker/engine CPU limits."""

    budget_mb = float(resource_budget_mb)
    if budget_mb <= 0:
        raise ValueError("resource_budget_mb must be positive")

    available_gb = budget_mb / 1024.0
    # ``EASYICU_OVERRIDE_MEMORY_GB`` models total memory and derives available
    # memory as 70%.  The public resource budget is explicitly *available*
    # memory, so invert that model rather than silently shrinking the contract.
    modeled_total_gb = available_gb / _RESOURCE_BUDGET_AVAILABLE_FRACTION
    # A real 8-GiB cgroup run reached memory.max and OOM-killed the isolated
    # MIMIC-IV medications worker at both 30k and 20k stays while this tier
    # allowed two bucket/Arrow/DuckDB workers.  The module itself was the only
    # active module process, so database-level serialization could not protect
    # the envelope. Default small formal workers to one engine thread.
    # Patient batching remains the independent scale lever.
    if modeled_total_gb <= _RESOURCE_BUDGET_SINGLE_WORKER_TOTAL_GB:
        worker_cap = 1
    elif modeled_total_gb >= 128:
        worker_cap = 64
    elif modeled_total_gb >= 64:
        worker_cap = 32
    elif modeled_total_gb >= 32:
        worker_cap = 16
    elif modeled_total_gb > 16:
        worker_cap = 8
    else:
        worker_cap = 2

    duckdb_memory_mb = max(
        1024,
        min(
            _RESOURCE_BUDGET_MAX_DUCKDB_MEMORY_MB,
            int(budget_mb * 0.25),
        ),
    )
    if stop_bound:
        # A small stay batch can still open a full engine buffer. Keep the
        # low-memory DuckDB buffer ceiling at every tier.
        duckdb_memory_mb = min(duckdb_memory_mb, 2048)
    cache_budget_mb = (
        _RESOURCE_BUDGET_LOW_MEMORY_CACHE_MB
        if modeled_total_gb <= 24
        else max(
            _RESOURCE_BUDGET_LOW_MEMORY_CACHE_MB,
            int(budget_mb * 0.25),
        )
    )
    cpu_limits = _cpu_execution_limits(worker_cap, max_workers=max_workers, stop_bound=stop_bound)
    if stop_bound:
        engine_threads = max(cpu_limits["arrow_threads"], cpu_limits["duckdb_threads"])
        stop_bound_limits = {
            # Wide MEDIAN state can exceed the DuckDB buffer limit.
            "wide_column_batch_size": _execution_env_cap("EASYICU_WIDE_COLUMN_BATCH_SIZE", 2),
            "reason": f"stop_bound_single_worker_engine_threads={engine_threads}",
        }
    else:
        stop_bound_limits = {}
    return {
        "resource_budget_mb": round(budget_mb, 1),
        "modeled_total_memory_gb": round(modeled_total_gb, 6),
        **cpu_limits,
        "duckdb_memory_limit_mb": duckdb_memory_mb,
        "resolver_cache_budget_mb": cache_budget_mb,
        **stop_bound_limits,
    }

# A full-cohort one-shot is not admitted merely because the generic
# per-stay formula happens to cover the cohort.  The 2026-08-03 full-six run
# showed that source-table shape and score-grid construction dominate that
# simple model for several databases: MIMIC-III about 61,530 stays reached about
# 16.83 GiB process-tree RSS, AUMC about 23,110 stays reached about 29.31 GiB, and
# one 67k eICU batch reached about 15.6 GiB in ``other_scores``.  Use rounded-up
# release measurements as conservative *initial-pilot* references.  Every
# module can still grow after its first measured batch, so this does not create
# a fixed low-memory tier.
_STREAM_ONESHOT_MIN_AVAILABLE_MB = 24 * 1024
_STREAM_CALIBRATION_QUANTUM = 1_000
_STREAM_UNMEASURED_ONESHOT_GUARD_DATABASES = frozenset({"mimic", "miiv", "aumc"})
_STREAM_CALIBRATED_REFERENCE = {
    # database: (observed stays, conservative process-tree peak MiB)
    "mimic": (61_532, 18 * 1024),
    "miiv": (94_458, 15 * 1024),
    "eicu": (67_000, 16 * 1024),
    "aumc": (23_106, 30 * 1024),
    "hirid": (33_905, 14 * 1024),
    "sic": (27_386, 10 * 1024),
}

# Full-cohort, one-module-at-a-time measurements are stronger evidence than the
# database-wide guard above.  These profiles admit the fastest path only for
# the measured database/cohort/module scope.  Modules run sequentially in
# isolated workers, so a multi-module request needs the maximum threshold, not
# the sum.  ``required_available_mb`` is derived from peak process-tree RSS
# with 10% launch headroom; for example blood_gas needs 1,824.1 MiB, so 2 GiB
# currently available is enough for a full MIMIC-IV one-shot.
_MEASURED_ONESHOT_HEADROOM = 1.10
# eICU-CRD full-cohort one-shot attempts under an 8 GiB no-swap cgroup at
# d93795ce4 (2026-11-23): an external stop at 7,440 MiB process-tree RSS
# ended these modules. Each value is therefore a lower bound on the one-shot
# peak, not a completed profile. It applies only at the measured cohort scale,
# whose reported count was rounded down to ten.
_EICU_RSS_STOP_COHORT_MIN = 200_850
_EICU_ONESHOT_RSS_STOP_GIB = {
    "chemistry": 7.29,
    "vasopressors": 7.28,
    # 19cc25dba, 12 GiB no-swap cgroup, four workers. The ventilator
    # external stop and vitals one-shot guard trip supersede the 8 GiB bounds.
    "ventilator": 11.14,
    "vitals": 10.74,
    # 19cc25dba, 12 GiB no-swap cgroup, four workers. The external stop ended
    # the attempt before completion, so this is a lower bound on one-shot RSS.
    "other_scores": 10.98,
}
# Vitals completed with 12,550 stays per batch in that envelope after larger
# attempts tripped. Use it as a pilot ceiling and scale down against the stop
# bound. The lower bound alone gives no reliable per-stay memory estimate.
_STOP_BOUND_PILOT_MAX_STAYS = 12_550
# Full-cohort eICU-CRD SOFA-2 under no-swap cgroups: 92a8b37e2 at
# 8,192 MiB peaked at 7,152.89 MiB process-tree RSS, and ab264b5eb at
# 12,288 MiB peaked at 10,738 MiB. Both runs downgraded once from the
# 25,000-stay plan. Charge the higher whole-run peak to the 12,500-stay
# retry ceiling, since the samples do not separate the stopped attempt
# from the completed retry. Keep a separate allowance for the fixed
# working set, including engine buffers and publication.
_STOP_BOUND_BATCH_RSS_OBSERVATIONS = {
    # (database, module): (cohort floor, retry ceiling, peak MiB)
    ("eicu", "sofa2_score"): (_EICU_RSS_STOP_COHORT_MIN, 12_500, 10_738.0),
}
_STOP_BOUND_BATCH_RSS_RESERVE_MB = 2_048.0
_STOP_BOUND_BATCH_RSS_TARGET_FRACTION = 0.80
# Round up the largest measured peak / generic per-stay estimate (9.6728,
# from AUMC respiratory's batch profile). Stopped one-shots are only bounds.
_STOP_BOUND_UNPROFILED_PEAK_FACTOR = 10.0
_MEASURED_ONESHOT_PROFILES: Mapping[str, Mapping[str, Mapping[str, float]]] = {
    "hirid": {},
    "aumc": {
        # Full-cohort module measurements from the sealed 23,106-stay AUMC
        # extraction. These owners are outside the later IMV/SOFA semantic
        # repair; the deterministic worker envelope only reduces their lower-
        # layer concurrency/cache limits. Keep the three historically heavy
        # owners (respiratory, ventilator and other_scores) out of this table;
        # all three now have current 8-GiB batch evidence below.
        "demographics": {"cohort_stays": 23_106, "peak_rss_mb": 210.1, "seconds": 0.4},
        "outcome": {"cohort_stays": 23_106, "peak_rss_mb": 193.5, "seconds": 0.3},
        "blood_gas": {"cohort_stays": 23_106, "peak_rss_mb": 2_207.2, "seconds": 11.7},
        "hematology": {"cohort_stays": 23_106, "peak_rss_mb": 2_060.8, "seconds": 78.9},
        "chemistry": {"cohort_stays": 23_106, "peak_rss_mb": 1_665.7, "seconds": 74.9},
        "vasopressors": {"cohort_stays": 23_106, "peak_rss_mb": 2_253.5, "seconds": 7.4},
        "vitals": {"cohort_stays": 23_106, "peak_rss_mb": 4_101.1, "seconds": 73.5},
        "renal": {"cohort_stays": 23_106, "peak_rss_mb": 4_101.8, "seconds": 67.2},
        "medications": {"cohort_stays": 23_106, "peak_rss_mb": 3_782.0, "seconds": 29.5},
        "neurological": {"cohort_stays": 23_106, "peak_rss_mb": 2_035.7, "seconds": 13.1},
        "circulatory": {"cohort_stays": 23_106, "peak_rss_mb": 3_677.6, "seconds": 29.6},
        "sepsis_shared": {"cohort_stays": 23_106, "peak_rss_mb": 1_531.7, "seconds": 1.3},
    },
    "eicu": {
        # Maxima include the completed caller-tree peaks at 19cc25dba
        # (full cohort, 12 GiB no swap, four workers).
        "demographics": {"cohort_stays": 200_859, "peak_rss_mb": 1.58 * 1024},
        "outcome": {"cohort_stays": 200_859, "peak_rss_mb": 1.12 * 1024},
        "blood_gas": {"cohort_stays": 200_859, "peak_rss_mb": 6.45 * 1024},
        "hematology": {"cohort_stays": 200_859, "peak_rss_mb": 4.61 * 1024},
        "chemistry": {"cohort_stays": 200_859, "peak_rss_mb": 9.17 * 1024},
        "renal_urine_chem": {"cohort_stays": 200_859, "peak_rss_mb": 2.29 * 1024},
        "vasopressors": {"cohort_stays": 200_859, "peak_rss_mb": 5_517.3, "seconds": 21.048},
        "ventilator": {"cohort_stays": 200_859, "peak_rss_mb": 7_435.9, "seconds": 105.388},
        "vitals": {"cohort_stays": 200_859, "peak_rss_mb": 5_362.4, "seconds": 158.082},
        "neurological": {"cohort_stays": 200_859, "peak_rss_mb": 5_073.9, "seconds": 88.829},
        "sepsis_shared": {"cohort_stays": 200_859, "peak_rss_mb": 4_977.7, "seconds": 11.817},
        # ``sofa2_score`` and ``sepsis3_sofa2`` remain excluded from the
        # one-shot registry after the 2026-09-04 eICU IMV ascertainment update.
        # Their replacement 25k streamed measurements live below.
    },
    "miiv": {
        "demographics": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 808.484,
            "seconds": 2.4,
        },
        "outcome": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 1_344.266,
            "seconds": 2.5,
        },
        "blood_gas": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 1_658.219,
            "seconds": 5.4,
        },
        "vasopressors": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 2_060.812,
            "seconds": 13.2,
        },
        "hematology": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 2_620.938,
            "seconds": 27.3,
        },
        "chemistry": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 2_651.5,
            "seconds": 60.3,
        },
        "ventilator": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 1_633.75,
            "seconds": 78.7,
        },
        "vitals": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 3_544.406,
            "seconds": 107.3,
        },
        "respiratory": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 5_077.9,
            "seconds": 73.137,
        },
        "neurological": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 4_604.9,
            "seconds": 70.912,
        },
        "circulatory": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 4_721.5,
            "seconds": 334.370,
        },
        "sepsis_shared": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 4_627.9,
            "seconds": 21.724,
        },
        "other_scores": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 4_821.9,
            "seconds": 190.594,
        },
        "sofa1_score": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 6_259.9,
            "seconds": 165.533,
        },
        "sepsis3_sofa1": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 5_749.6,
            "seconds": 267.852,
        },
        "sepsis3_sofa2": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 7_286.7,
            "seconds": 428.684,
        },
        # lead-r13 (2026-11-05): full-cohort one-module measurement of the
        # 20th module, local profile (MemoryMax 14G, 4 cores).
        "renal_urine_chem": {
            "cohort_stays": 94_458,
            "peak_rss_mb": 1_249.5,
            "seconds": 7.6,
        },
    },
    "mimic": {
        "demographics": {"cohort_stays": 61_532, "peak_rss_mb": 1_008.5, "seconds": 12.177},
        "outcome": {"cohort_stays": 61_532, "peak_rss_mb": 612.3, "seconds": 1.840},
        "blood_gas": {"cohort_stays": 61_532, "peak_rss_mb": 1_936.3, "seconds": 8.244},
        "hematology": {"cohort_stays": 61_532, "peak_rss_mb": 2_637.5, "seconds": 14.076},
        "chemistry": {"cohort_stays": 61_532, "peak_rss_mb": 2_823.9, "seconds": 24.563},
        "vasopressors": {"cohort_stays": 61_532, "peak_rss_mb": 7_415.4, "seconds": 111.911},
        "ventilator": {"cohort_stays": 61_532, "peak_rss_mb": 2_220.9, "seconds": 91.871},
        "vitals": {"cohort_stays": 61_532, "peak_rss_mb": 6_577.7, "seconds": 68.271},
        "respiratory": {"cohort_stays": 61_532, "peak_rss_mb": 7_182.0, "seconds": 96.099},
        "neurological": {"cohort_stays": 61_532, "peak_rss_mb": 6_044.1, "seconds": 39.021},
        "circulatory": {"cohort_stays": 61_532, "peak_rss_mb": 6_159.8, "seconds": 447.094},
        "sepsis_shared": {"cohort_stays": 61_532, "peak_rss_mb": 5_659.3, "seconds": 11.110},
        # lead-r13 (2026-11-05): full-cohort one-module measurement of the
        # 20th module, local profile (MemoryMax 14G, 4 cores).
        "renal_urine_chem": {"cohort_stays": 61_532, "peak_rss_mb": 1_278.9, "seconds": 4.0},
    }
}

# A profile is evidence for the exact dependency/semantic implementation that
# produced it, not a permanent property of a module name.  Keep invalidations
# executable and testable instead of leaving a warning only in release notes.
# A key listed here must not also appear in either measured profile registry.
_INVALIDATED_MEASURED_PROFILES: Mapping[
    tuple[str, str], Mapping[str, str]
] = {}

# Modules whose full-cohort one-shot crossed the 8-GiB release contract keep a
# separate measured batch profile. A successful batch peak authorises only the
# recorded batch size (or a smaller one), never an unmeasured one-shot. This is
# intentionally independent of ``MAX_EXTRACT_CHUNKS``: real eICU evidence shows
# that respiratory/circulatory need five balanced patient batches at 8 GiB,
# while three larger batches cross the same hard RSS limit.
_MEASURED_BATCH_PROFILES: Mapping[str, Mapping[str, Mapping[str, float]]] = {
    "miiv": {
        # The earlier one-shot profile predates the current medication loader
        # and native publication path. Under the strict 8-GiB cgroup, 20k was
        # OOM-killed while a full-cohort 10k isolated/deferred-merge canary
        # completed at a 6,132.1-MiB cgroup peak. Its 10% launch headroom makes
        # the 6,052.1-MiB formal worker budget select 5k automatically.
        "medications": {
            "cohort_stays": 94_458,
            "batch_size": 10_000,
            "peak_rss_mb": 6_132.1,
            "seconds": 346.567,
        },
        # Current KDIGO/episode-bound code at 62b025f9.  Five isolated 20k
        # batches with deferred merge completed under the 8-GiB contract.  The
        # largest internal batch sample exceeded the coarser module sampler.
        # The older full-cohort table came from e0621aa1, before the current
        # episode-bound and null-urine corrections, so it is not an equality
        # oracle for this profile.
        "renal": {
            "cohort_stays": 94_458,
            "batch_size": 20_000,
            "peak_rss_mb": 4_900.5,
            "seconds": 1_291.2,
        },
        # Current SOFA-2 semantics at 486bb169. Four 30k streamed partitions
        # matched the current one-shot table's complete row-multiset
        # fingerprint. The batch peak stays below 8 GiB; the separately
        # observed 13,896.5-MiB one-shot peak authorises an automatic one-shot
        # only when that full-cohort measurement plus headroom fits.
        "sofa2_score": {
            "cohort_stays": 94_458,
            "batch_size": 30_000,
            "peak_rss_mb": 5_056.7,
            "full_cohort_peak_rss_mb": 13_896.5,
            "seconds": 1_985.6,
        },
    },
    "aumc": {
        # SOFA-1: the smallest rounded two-partition candidate (12k) crossed
        # the hard stop, while 8k completed the three-partition closure.  The
        # external process-tree peak is the larger of the two samplers.
        "sofa1_score": {
            "cohort_stays": 23_106,
            "batch_size": 8_000,
            "peak_rss_mb": 6_535.4,
            "seconds": 574.9,
        },
        "sepsis3_sofa1": {
            "cohort_stays": 23_106,
            "batch_size": 8_000,
            "peak_rss_mb": 857.4,
            "seconds": 2.8,
        },
        # Exact post-SOFA2-semantics boundary search under the deterministic
        # 8,192-MiB execution envelope.  Both 7k and 6k crossed the 7,447-MiB
        # hard stop; 5k completed all five partitions at commit 2964e85a.
        # Use the larger internal sampler peak rather than the lower external
        # process-tree sample so the admission threshold remains conservative.
        "sofa2_score": {
            "cohort_stays": 23_106,
            "batch_size": 5_000,
            "peak_rss_mb": 6_583.5,
            "seconds": 927.2,
        },
        "sepsis3_sofa2": {
            "cohort_stays": 23_106,
            "batch_size": 5_000,
            "peak_rss_mb": 1_110.9,
            "seconds": 2.4,
        },
        # With isolated batches and deferred merging, 5k completed five
        # partitions. Larger candidates failed EARLIER implementations, not
        # this final path: this is a measured plan, not a minimum-batch proof.
        # Use the largest internal batch sample because
        # it exceeded the external monitor's coarser whole-run peak.
        "respiratory": {
            "cohort_stays": 23_106,
            "batch_size": 5_000,
            "peak_rss_mb": 7_254.6,
            "seconds": 836.0,
        },
        # After the native-mode and raw tidal-volume repairs (a86b4fd6), 8k
        # completed all three same-process partitions and native publication
        # at a 6,281.5-MiB external peak. Independent full-source oracles passed
        # for both axes and pooled tidal volume (at its float32 precision).
        # Larger failed candidates used older code; this is a verified plan,
        # not proof of the minimum partition count or globally fastest time.
        "ventilator": {
            "cohort_stays": 23_106,
            "batch_size": 8_000,
            "peak_rss_mb": 6_281.5,
            "seconds": 399.5,
        },
        # The 12k rounded two-partition candidate crossed the 7,447-MiB hard
        # stop. The 8k candidate completed all three same-process streamed
        # partitions with a 7,069.1-MiB external peak and exact logical
        # equality to the sealed 2,580,685-row native table.
        "other_scores": {
            "cohort_stays": 23_106,
            "batch_size": 8_000,
            "peak_rss_mb": 7_069.1,
            "seconds": 436.3,
        },
    },
    "eicu": {
        # lead-r13 (2026-11-06), after 089701e34 moved single-file eICU
        # tables onto the DuckDB path without the table cache: the one-shot
        # rose from 11,249.3 MiB (486bb169) to a 16.66-GiB cgroup peak and
        # was OOM-killed at 14 GiB; 50k streamed partitions peaked at
        # 5.62 GiB (both full cohort, product thread defaults).
        "medications": {
            "cohort_stays": 200_859,
            "batch_size": 50_000,
            "peak_rss_mb": 5_755.0,
            "full_cohort_peak_rss_mb": 17_060.0,
            "seconds": 550.8,
        },
        # The stale full-cohort profile crossed 8 GiB after the current
        # KDIGO/episode-bound changes. At commit 589d2e85, 50k isolated
        # batches plus a deferred merge completed all five partitions; use
        # the largest internal batch sample, which exceeded the coarser
        # whole-module sampler.
        "renal": {
            "cohort_stays": 200_859,
            "batch_size": 50_000,
            "peak_rss_mb": 6_102.5,
            "seconds": 651.8,
        },
        "respiratory": {
            "cohort_stays": 200_859,
            "batch_size": 50_000,
            "peak_rss_mb": 6_252.8,
            "seconds": 251.704,
        },
        "circulatory": {
            "cohort_stays": 200_859,
            "batch_size": 50_000,
            "peak_rss_mb": 6_172.8,
            "seconds": 494.721,
        },
        "other_scores": {
            "cohort_stays": 200_859,
            "batch_size": 67_000,
            "peak_rss_mb": 6_512.3,
            "seconds": 436.285,
        },
        "sofa1_score": {
            "cohort_stays": 200_859,
            "batch_size": 67_000,
            "peak_rss_mb": 6_316.5,
            "seconds": 512.467,
        },
        "sepsis3_sofa1": {
            "cohort_stays": 200_859,
            "batch_size": 67_000,
            "peak_rss_mb": 6_294.5,
            "seconds": 586.933,
        },
        # Full post-IMV SOFA-2 closure at 51d88010 under the deterministic
        # 8,192-MiB lower-layer envelope. The output hashes exactly match the
        # pre-optimization 46c71e0a benchmark; only NumPy-buffered urine-window
        # assignment changed. The newer stop-bound profile above owns
        # full-cohort SOFA-2 sizing. This measurement remains in the plan
        # receipt as the historical batch profile.
        "sofa2_score": {
            "cohort_stays": 200_859,
            "batch_size": 25_000,
            "peak_rss_mb": 3_519.7,
            "seconds": 1_731.9,
        },
        "sepsis3_sofa2": {
            "cohort_stays": 200_859,
            "batch_size": 25_000,
            "peak_rss_mb": 2_896.6,
            "seconds": 12.8,
        },
    },
    "hirid": {
        # B1's opt-in fluid-counter module retains its own measured profile.
        "fluid_io": {
            "cohort_stays": 33_905,
            "batch_size": 10_000,
            "peak_rss_mb": 5_032.5,
        },
        # Full v6 refresh closure at 4f42b51e under the deterministic
        # 8,192-MiB envelope. These profiles replace the older renal one-shot
        # evidence because the HiRID source-time boundary semantics changed.
        # The two Sepsis outputs are structural zero-row tables, matching v5,
        # because sepsis_shared has no timed suspicion evidence in this source.
        "demographics": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 482.0,
            "seconds": 102.5,
        },
        "blood_gas": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 478.9,
            "seconds": 59.3,
        },
        "chemistry": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 673.9,
            "seconds": 496.4,
        },
        "respiratory": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 2_025.2,
            "seconds": 588.7,
        },
        "vasopressors": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 2_100.4,
            "seconds": 73.2,
        },
        "medications": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 1_486.9,
            "seconds": 247.8,
        },
        "renal": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 1_677.7,
            "seconds": 680.9,
        },
        "sofa1_score": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 2_371.5,
            "seconds": 732.3,
        },
        "sofa2_score": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 2_141.3,
            "seconds": 998.2,
        },
        "sepsis3_sofa1": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 171.6,
            "seconds": 0.8,
        },
        "sepsis3_sofa2": {
            "cohort_stays": 33_905,
            "batch_size": 14_000,
            "peak_rss_mb": 171.6,
            "seconds": 0.8,
        },
    },
    "mimic": {
        # The current KDIGO/episode-bound implementation crossed 13 GiB when
        # admitted by its stale full-cohort profile. At commit 6ca37694, 20k
        # isolated batches plus deferred merge completed all four partitions
        # and matched the current one-shot table by bidirectional EXCEPT ALL.
        "renal": {
            "cohort_stays": 61_532,
            "batch_size": 20_000,
            "peak_rss_mb": 5_287.4,
            "seconds": 993.1,
        },
        "medications": {
            "cohort_stays": 61_532,
            "batch_size": 31_000,
            "peak_rss_mb": 7_236.8,
            "seconds": 383.955,
        },
        # Full MIMIC-III score closure at e0315e05 under the deterministic
        # 8,192-MiB envelope. The 20k profile completed all four partitions;
        # score workers stayed below 3.5 GiB while the lightweight Sepsis
        # consumers reused the freshly published score tables.
        "sofa1_score": {
            "cohort_stays": 61_532,
            "batch_size": 20_000,
            "peak_rss_mb": 3_325.7,
            "seconds": 877.4,
        },
        "sofa2_score": {
            "cohort_stays": 61_532,
            "batch_size": 20_000,
            "peak_rss_mb": 3_406.5,
            "seconds": 1_398.7,
        },
        "sepsis3_sofa1": {
            "cohort_stays": 61_532,
            "batch_size": 20_000,
            "peak_rss_mb": 2_068.5,
            "seconds": 17.0,
        },
        "sepsis3_sofa2": {
            "cohort_stays": 61_532,
            "batch_size": 20_000,
            "peak_rss_mb": 2_068.5,
            "seconds": 17.0,
        },
    },
    "sic": {
        # Full v6 refresh closure at 12d8595c under the deterministic
        # 8,192-MiB envelope. The 16k profile completed both partitions after
        # SIC episode-bound enforcement. Sepsis outputs remain structural
        # zero-row tables, matching the sealed v5 source.
        "demographics": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 325.0,
            "seconds": 1.4,
        },
        "blood_gas": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 487.4,
            "seconds": 3.9,
        },
        "chemistry": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 1_202.7,
            "seconds": 16.0,
        },
        "respiratory": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 4_802.1,
            "seconds": 78.1,
        },
        "vasopressors": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 625.3,
            "seconds": 14.9,
        },
        "medications": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 657.6,
            "seconds": 29.1,
        },
        "renal": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 5_038.3,
            "seconds": 224.7,
        },
        "sofa1_score": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 5_223.0,
            "seconds": 101.6,
        },
        "sofa2_score": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 4_765.9,
            "seconds": 177.8,
        },
        "sepsis3_sofa1": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 168.1,
            "seconds": 0.6,
        },
        "sepsis3_sofa2": {
            "cohort_stays": 27_386,
            "batch_size": 16_000,
            "peak_rss_mb": 168.1,
            "seconds": 0.6,
        },
    },
}


@dataclass(frozen=True)
class ExtractionResourcePlan:
    """Typed, user-visible decision for one extraction request."""

    mode: str
    reason_code: str
    batch_size: int
    available_memory_mb: float
    required_available_memory_mb: Optional[float]
    measured_peak_rss_mb: Optional[float]
    modules: tuple[str, ...]
    advisory: Optional[str] = None
    advisory_zh: Optional[str] = None
    one_shot_stop_lower_bound_mb: Optional[float] = None
    planned_peak_rss_mb: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "reason_code": self.reason_code,
            "batch_size": self.batch_size,
            "available_memory_mb": round(self.available_memory_mb, 1),
            "required_available_memory_mb": (
                None
                if self.required_available_memory_mb is None
                else round(self.required_available_memory_mb, 1)
            ),
            "measured_peak_rss_mb": (
                None
                if self.measured_peak_rss_mb is None
                else round(self.measured_peak_rss_mb, 1)
            ),
            "modules": list(self.modules),
            "advisory": self.advisory,
            "advisory_zh": self.advisory_zh,
            **(
                {"one_shot_stop_lower_bound_mb": round(self.one_shot_stop_lower_bound_mb, 1)}
                if self.one_shot_stop_lower_bound_mb is not None else {}
            ),
            **(
                {"planned_peak_rss_mb": round(self.planned_peak_rss_mb, 1)}
                if self.planned_peak_rss_mb is not None else {}
            ),
        }


def _normalise_stream_database(database: str) -> str:
    """Return the canonical stream-planning database name."""

    normalized = str(database).strip().lower()
    return {
        "mimiciii": "mimic",
        "mimic-iii": "mimic",
        "mimiciv": "miiv",
        "mimic-iv": "miiv",
    }.get(normalized, normalized)


def _invalidated_profile_modules(
    database: str,
    modules: Optional[Sequence[str]],
) -> tuple[str, ...]:
    """Return requested modules whose old resource evidence is quarantined."""

    normalized = _normalise_stream_database(database)
    return tuple(
        module
        for module in dict.fromkeys(str(module) for module in modules or ())
        if (normalized, module) in _INVALIDATED_MEASURED_PROFILES
    )


def _stream_calibration(database: str) -> Optional[tuple[int, float]]:
    """Return the conservative release calibration for one database alias."""

    return _STREAM_CALIBRATED_REFERENCE.get(_normalise_stream_database(database))


def _dominant_oneshot_stop_bound_mb(
    database: str, modules: Sequence[str], num_patients: int,
) -> float:
    """Return the largest stop bound that exceeds completed evidence."""
    if _normalise_stream_database(database) != "eicu" or num_patients < _EICU_RSS_STOP_COHORT_MIN:
        return 0.0
    profiles = _MEASURED_ONESHOT_PROFILES.get("eicu", {})
    largest_bound = 0.0
    for module in modules:
        bound = _EICU_ONESHOT_RSS_STOP_GIB.get(module, 0) * 1024
        profile = profiles.get(module, {})
        completed_peak = (
            profile["peak_rss_mb"] if num_patients <= profile.get("cohort_stays", 0) else 0.0
        )
        if bound > completed_peak:
            largest_bound = max(largest_bound, bound)
    return largest_bound


def _stop_bound_batch_observation(
    normalized_database: str, module: str, total: int,
) -> Optional[tuple[int, float]]:
    observation = _STOP_BOUND_BATCH_RSS_OBSERVATIONS.get((normalized_database, module))
    if observation is not None:
        cohort_floor, size, peak = observation
        if total >= cohort_floor:
            return size, peak
    return None


def _stop_bound_batch_projection(
    normalized_database: str, module: str, total: int,
) -> tuple[int, float]:
    """Return the stay ceiling and RSS per stay for the stop-bound plan."""
    observation = _stop_bound_batch_observation(normalized_database, module, total)
    if observation is not None:
        size, peak = observation
        return size, peak / size
    batch = _MEASURED_BATCH_PROFILES.get(normalized_database, {}).get(module)
    one_shot = _MEASURED_ONESHOT_PROFILES.get(normalized_database, {}).get(module)
    for profile in (batch, one_shot):
        if profile is not None and total <= profile["cohort_stays"]:
            size = int(profile.get("batch_size", profile["cohort_stays"]))
            return size, profile["peak_rss_mb"] / size
    return (
        _STOP_BOUND_PILOT_MAX_STAYS,
        _STOP_BOUND_UNPROFILED_PEAK_FACTOR * _STREAM_BATCH_MB_PER_STAY,
    )


def _apply_stop_bound_batch_headroom(
    database: str,
    modules: Sequence[str],
    total: int,
    batch_size: int,
    available: float,
) -> tuple[int, float]:
    """Cap a common batch using the tightest ceiling and largest RSS charge."""
    normalized = _normalise_stream_database(database)
    projections = {
        module: _stop_bound_batch_projection(normalized, module, total) for module in modules
    }
    module = max(projections, key=lambda name: projections[name][1])
    rss_per_stay = projections[module][1]
    reserve = _STOP_BOUND_BATCH_RSS_RESERVE_MB
    target_mb = available * _STOP_BOUND_BATCH_RSS_TARGET_FRACTION
    if target_mb < reserve + rss_per_stay:
        reason = "resource_budget_rss_plan_below_floor"
        raise ExtractionResourceBudgetExceeded(module, reason, 1, {
            "guard_code": reason,
            "planned_peak_rss_mb": reserve + rss_per_stay,
            "target_mb": target_mb,
        })
    ceiling = min(size for size, _ in projections.values())
    capacity = int(min(ceiling, (target_mb - reserve) / rss_per_stay))
    size = min(batch_size, max(1, capacity))
    return size, reserve + rss_per_stay * size


def _measured_oneshot_requirement(
    database: str,
    modules: Optional[Sequence[str]],
    num_patients: int,
) -> Optional[tuple[float, float]]:
    """Return ``(required_available_mb, measured_peak_mb)`` when fully covered.

    A profile is never extrapolated beyond its measured cohort and a mixed
    measured/unmeasured request is treated as unmeasured.  This keeps a light
    module result from silently authorising a heavier module.
    """

    requested_modules = tuple(dict.fromkeys(str(module) for module in modules or ()))
    if not requested_modules or _dominant_oneshot_stop_bound_mb(
        database, requested_modules, num_patients,
    ):
        return None
    normalized_database = _normalise_stream_database(database)
    profiles = _MEASURED_ONESHOT_PROFILES.get(normalized_database, {})
    selected = []
    for module in requested_modules:
        profile = profiles.get(module)
        if profile is None or int(num_patients) > int(profile["cohort_stays"]):
            return None
        selected.append(profile)
    measured_peak_mb = max(float(profile["peak_rss_mb"]) for profile in selected)
    return measured_peak_mb * _MEASURED_ONESHOT_HEADROOM, measured_peak_mb


def _measured_batch_recommendation(
    database: str,
    modules: Optional[Sequence[str]],
    num_patients: int,
) -> Optional[tuple[int, float, float, Optional[float]]]:
    """Return the registered fully-covered measured batch recommendation.

    The tuple is ``(batch_size, required_available_mb, measured_peak_mb,
    full_cohort_required_mb)``. The last value is present only when every
    selected module has a direct full-cohort measurement; it prevents a small
    batch measurement from accidentally authorising an unsafe one-shot while
    still allowing 16/32/64-GiB hosts to use measured fast paths.
    One-shot-profiled modules do not constrain a mixed request's batch size;
    every requested module must nevertheless have either a one-shot or batch
    profile so an unmeasured module cannot borrow another module's authority.
    """

    requested_modules = tuple(dict.fromkeys(str(module) for module in modules or ()))
    if not requested_modules:
        return None
    normalized_database = _normalise_stream_database(database)
    oneshot_profiles = _MEASURED_ONESHOT_PROFILES.get(normalized_database, {})
    batch_profiles = _MEASURED_BATCH_PROFILES.get(normalized_database, {})
    selected_profiles = []
    selected_batches = []
    for module in requested_modules:
        batch_profile = batch_profiles.get(module)
        oneshot_profile = oneshot_profiles.get(module)
        profile = batch_profile or oneshot_profile
        if profile is None or int(num_patients) > int(profile["cohort_stays"]):
            return None
        selected_profiles.append(profile)
        if batch_profile is not None:
            selected_batches.append(batch_profile)
    if not selected_batches:
        return None
    batch_size = min(int(profile["batch_size"]) for profile in selected_batches)
    # The aggregate request is only a summary, but it must still be
    # conservative: a one-shot module executes sequentially beside the batch
    # modules and can own the largest peak (for example eICU ventilator).
    measured_peak_mb = max(
        float(profile["peak_rss_mb"]) for profile in selected_profiles
    )
    full_cohort_peaks = []
    for profile in selected_profiles:
        full_peak = profile.get("full_cohort_peak_rss_mb")
        if full_peak is None and "batch_size" not in profile:
            full_peak = profile["peak_rss_mb"]
        if full_peak is None:
            full_cohort_peaks = []
            break
        full_cohort_peaks.append(float(full_peak))
    full_cohort_required_mb = (
        max(full_cohort_peaks) * _MEASURED_ONESHOT_HEADROOM
        if full_cohort_peaks
        else None
    )
    return (
        min(int(num_patients), batch_size),
        measured_peak_mb * _MEASURED_ONESHOT_HEADROOM,
        measured_peak_mb,
        full_cohort_required_mb,
    )


def _quantize_stream_capacity(capacity: float, quantum: int) -> int:
    """Round a positive stay capacity down without falling below 5k."""

    quantized = (max(0, int(capacity)) // int(quantum)) * int(quantum)
    return max(_STREAM_BATCH_MIN, min(_STREAM_BATCH_MAX, quantized))


def _scale_measured_batch_above_baseline(
    recorded_batch_size: int,
    required_available_mb: float,
    available_memory_mb: float,
    total_patients: int,
    full_cohort_required_mb: Optional[float] = None,
) -> int:
    """Spend memory above the 8-GiB measured envelope on larger batches.

    The recorded batch remains authoritative at the formal baseline and is the
    floor above it.  A larger batch must fit the memory left after the stream
    reserve with every stay charged ``_SCALED_BATCH_PEAK_FACTOR`` times its
    profiled peak-per-stay (10% headroom already included).
    """

    recorded = min(max(1, int(recorded_batch_size)), int(total_patients))
    available = max(0.0, float(available_memory_mb))
    if available <= _MEASURED_BATCH_BASELINE_AVAILABLE_MB:
        return recorded
    if (
        full_cohort_required_mb is not None
        and available >= float(full_cohort_required_mb)
    ):
        return int(total_patients)

    # Above the baseline, keep the stream reserve and charge every stay
    # _SCALED_BATCH_PEAK_FACTOR times its profiled cost: profiles are 8-GiB
    # measurements, while larger hosts run more workers and engine threads.
    # The recorded batch stays the floor it was verified at.
    usable = available - max(
        float(_STREAM_BATCH_MIN_RESERVE_MB),
        available * _STREAM_BATCH_RESERVE_FRACTION,
    )
    mib_per_stay = (
        max(1.0, float(required_available_mb)) / recorded * _SCALED_BATCH_PEAK_FACTOR
    )
    capacity = max(recorded, int(max(0.0, usable) / mib_per_stay))
    if capacity >= int(total_patients) and full_cohort_required_mb is None:
        return int(total_patients)
    quantized = (capacity // _STREAM_BATCH_QUANTUM) * _STREAM_BATCH_QUANTUM
    scaled = max(recorded, quantized)
    if full_cohort_required_mb is not None:
        # A known one-shot cliff remains authoritative until its measured
        # threshold fits. Avoid a nearly-full first batch and tiny residual by
        # keeping at least two balanced partitions below that threshold.
        scaled = min(scaled, (int(total_patients) + 1) // 2)
    return min(int(total_patients), scaled)


_PROCFS_ROOT = Path("/proc")
_CGROUP_V2_ROOT = Path("/sys/fs/cgroup")


@dataclass
class _ProcessTreeSnapshot:
    rss_by_pid: dict[int, float]
    children_by_pid: dict[int, list[int]]

    def subtree_rss_mb(self, root_pid: int) -> float:
        pending = [root_pid]
        for pid in pending:
            pending.extend(self.children_by_pid.get(pid, ()))
        return sum(self.rss_by_pid.get(pid, 0.0) for pid in pending)


def _procfs_process_tree_snapshot(root_pid: int) -> Optional[_ProcessTreeSnapshot]:
    """Walk Linux task children and read each process's resident pages once."""
    rss_by_pid: dict[int, float] = {}
    children_by_pid: dict[int, list[int]] = {}
    seen = {root_pid}
    pending = [root_pid]
    try:
        mib_per_page = os.sysconf("SC_PAGE_SIZE") / (1024.0**2)
        for pid in pending:
            process = _PROCFS_ROOT / str(pid)
            try:
                threads = list((process / "task").iterdir())
            except (FileNotFoundError, ProcessLookupError):
                if pid == root_pid:
                    return None
                continue
            # A child may have been created by any thread in the process.
            for thread in threads:
                try:
                    children = (thread / "children").read_text(encoding="ascii").split()
                except (FileNotFoundError, ProcessLookupError):
                    if thread.is_dir():
                        # A live task without this file indicates missing procfs support.
                        return None
                    continue
                for child in map(int, children):
                    if child not in seen:
                        seen.add(child)
                        pending.append(child)
                        children_by_pid.setdefault(pid, []).append(child)
            try:
                resident_pages = int((process / "statm").read_text(encoding="ascii").split()[1])
            except (FileNotFoundError, ProcessLookupError):
                if pid == root_pid:
                    return None
                continue
            rss_by_pid[pid] = resident_pages * mib_per_page
    except (OSError, IndexError, ValueError):
        return None
    return _ProcessTreeSnapshot(rss_by_pid, children_by_pid)


def _psutil_process_tree_snapshot(root_pid: int) -> _ProcessTreeSnapshot:
    import psutil

    root = psutil.Process(root_pid)
    rss_by_pid: dict[int, float] = {}
    children_by_pid: dict[int, list[int]] = {}
    seen = set()
    for process in [root, *root.children(recursive=True)]:
        pid = process.pid
        if pid in seen:
            continue
        seen.add(pid)
        try:
            if pid != root_pid:
                children_by_pid.setdefault(process.ppid(), []).append(pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        try:
            rss_by_pid[pid] = process.memory_info().rss / (1024.0**2)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return _ProcessTreeSnapshot(rss_by_pid, children_by_pid)


def _process_tree_snapshot(root_pid: int) -> _ProcessTreeSnapshot:
    if sys.platform.startswith("linux"):
        snapshot = _procfs_process_tree_snapshot(root_pid)
        if snapshot is not None:
            return snapshot
    try:
        return _psutil_process_tree_snapshot(root_pid)
    except Exception:
        if os.name == "posix":
            # The core API can be installed without psutil. Using only the
            # caller's rusage peak would miss the worker processes.
            import subprocess

            try:
                table = subprocess.check_output(
                    ["ps", "-A", "-o", "pid=,ppid=,rss="], text=True, timeout=1,
                )
                rss_by_pid = {}
                children_by_pid = {}
                for line in table.splitlines():
                    pid, parent, resident_kib = map(int, line.split())
                    rss_by_pid[pid] = resident_kib / 1024.0
                    children_by_pid.setdefault(parent, []).append(pid)
                tree = [root_pid]
                for pid in tree:
                    tree.extend(children_by_pid.get(pid, ()))
                return _ProcessTreeSnapshot(
                    {pid: rss_by_pid[pid] for pid in tree if pid in rss_by_pid},
                    {pid: children_by_pid[pid] for pid in tree if pid in children_by_pid},
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return _ProcessTreeSnapshot({}, {})


def _process_tree_rss_mb(root_pid: Optional[int] = None) -> float:
    """Return current RSS for the specified process tree, defaulting to this process."""
    snapshot = _process_tree_snapshot(os.getpid() if root_pid is None else root_pid)
    return sum(snapshot.rss_by_pid.values(), 0.0)


def _read_cgroup_memory_mb(path: Path) -> Optional[float]:
    try:
        value = int(path.read_text(encoding="ascii"))
        if value >= 0:
            return round(value / (1024.0**2), 1)
    except (OSError, ValueError):
        pass
    return None


def _caller_cgroup_memory_sample() -> Dict:
    """Read cgroup v2 accounting from the caller's own unified hierarchy."""
    def unavailable(reason: str) -> Dict:
        return {
            "cgroup_memory_current_mb": None,
            "cgroup_memory_peak_mb": None,
            "cgroup_memory_unavailable_reason": reason,
        }

    if not sys.platform.startswith("linux"):
        return unavailable("cgroup_v2_unsupported_platform")
    try:
        membership = (_PROCFS_ROOT / "self" / "cgroup").read_text(
            encoding="utf-8", errors="surrogateescape",
        ).splitlines()
    except OSError:
        return unavailable("cgroup_membership_unreadable")
    for line in membership:
        hierarchy, _, path = line.partition("::")
        if hierarchy == "0" and path.startswith("/"):
            directory = _CGROUP_V2_ROOT / path.lstrip("/")
            current = _read_cgroup_memory_mb(directory / "memory.current")
            peak = _read_cgroup_memory_mb(directory / "memory.peak")
            sample = {"cgroup_memory_current_mb": current, "cgroup_memory_peak_mb": peak}
            if current is None:
                sample["cgroup_memory_unavailable_reason"] = "cgroup_memory_current_unreadable"
            return sample
    return unavailable("cgroup_v2_membership_missing")


def _available_memory_mb() -> float:
    try:
        from ..runtime.memory_manager import get_available_memory_mb

        return max(0.0, float(get_available_memory_mb()))
    except Exception:
        return 0.0


_RSS_GUARD_BUDGET_FRACTION = 0.875
# The observed stop-bound attempts overshot a worker-only threshold by
# 453.3 MiB. At 8 and 12 GiB, 84% leaves 558.7 and 838.1 MiB respectively
# before the observed external stops, even before the projection contributes.
_RSS_GUARD_STOP_BOUND_BUDGET_FRACTION = 0.84
_RSS_GUARD_POLL_SECONDS = 0.05
_RSS_GUARD_BATCH_FLOOR = 1
_RSS_DOWNGRADE_REASON = "resource_budget_rss_downgrade"
_RSS_MEASURED_TREE = "caller_process_tree"


class ExtractionResourceBudgetExceeded(RuntimeError):
    """No smaller fixed batch can run under the requested RSS guard."""

    def __init__(self, module: str, reason_code: str, batch_size: int, rss_guard: Dict):
        super().__init__(f"{reason_code}: {module}")
        self.module = module
        self.reason_code = reason_code
        self.batch_size = batch_size
        self.rss_guard = rss_guard


class ExtractionWorkerCancelled(RuntimeError):
    """An export was cancelled while its extraction worker was active."""


class ExtractionWorkerError(RuntimeError):
    """A worker raised an exception that could not be reconstructed."""

    def __init__(self, original_type, original_message, reason_code, worker_traceback):
        self.original_type = original_type
        self.original_message = original_message
        self.reason_code = reason_code
        self.worker_traceback = worker_traceback
        super().__init__(f"{original_type}: {original_message}")
        self.add_note(worker_traceback)


class ExtractionWorkerExitError(RuntimeError):
    """A worker exited without a usable result."""

    reason_code = "extraction_worker_exited"

    def __init__(self, module, exit_code, rss_guard_tripped):
        self.exit_code = exit_code
        self.rss_guard_tripped = rss_guard_tripped
        super().__init__(f"{self.reason_code}: {module} (exit={exit_code})")


def _stop_bound_execution(database, modules, num_patients, budget_mb) -> bool:
    normalized = _normalise_stream_database(database)
    return budget_mb is not None and (
        bool(_dominant_oneshot_stop_bound_mb(normalized, modules, num_patients))
        or any(_stop_bound_batch_observation(normalized, module, num_patients) for module in modules)
    )


def _rss_threshold(budget_mb, *, stop_bound=False) -> Optional[float]:
    if budget_mb is None:
        return None
    fraction = (
        _RSS_GUARD_STOP_BOUND_BUDGET_FRACTION if stop_bound else _RSS_GUARD_BUDGET_FRACTION
    )
    return float(budget_mb) * fraction


def _process_tree_cpu_seconds() -> Optional[float]:
    """CPU charged to this process and its reaped children, including descendants."""
    try:
        import resource
    except ImportError:
        return None
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def _rss_retry_batch_size(size, threshold_mb, peak_mb, *, first_retry):
    next_size = size // 2
    if first_retry:
        next_size = min(next_size, int(size * (threshold_mb / peak_mb) * 0.6))
    return max(_RSS_GUARD_BATCH_FLOOR, next_size)


def _rss_downgrade_event(size, next_size, threshold_mb, observation) -> Dict:
    return {
        **observation,
        "previous_batch_size": size,
        "retry_batch_size": next_size,
        "reason_code": _RSS_DOWNGRADE_REASON,
        "threshold_mb": threshold_mb,
        "observation": dict(observation),
    }


def _stop_extraction_worker_tree(proc) -> None:
    """Stop the attempt and all of its isolated batch workers before cleanup."""
    if os.name == "posix":
        import signal

        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            # The child may still be bootstrapping, before setsid(). Catch a
            # group created in the interval between lookup and process kill.
            proc.kill()
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    else:
        import psutil

        try:
            root = psutil.Process(proc.pid)
            root.suspend()
            children = root.children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        proc.kill()
        psutil.wait_procs(children, timeout=5)
    proc.join()


def _join_extraction_worker(
    proc, rss_threshold_mb: Optional[float], *, cancelled=None,
) -> tuple[bool, Dict]:
    """Join the worker, returning whether the caller-tree guard stopped it."""
    if rss_threshold_mb is None or getattr(proc, "pid", None) is None:
        proc.join()
        return False, {}

    import time
    caller_pid = os.getpid()
    previous_rss = None
    previous_poll = None
    longest_period = longest_read = 0.0
    peak = 0.0
    observation: Dict = {}
    tripped = False
    while True:
        # A worker that exits before the first poll still needs a receipt.
        running = proc.exitcode is None
        if cancelled is not None and cancelled():
            if running:
                _stop_extraction_worker_tree(proc)
            raise ExtractionWorkerCancelled
        if observation and not running:
            break
        poll = time.monotonic()
        snapshot = _process_tree_snapshot(caller_pid)
        cgroup_sample = _caller_cgroup_memory_sample()
        rss_mb = sum(snapshot.rss_by_pid.values(), 0.0)
        longest_read = max(longest_read, time.monotonic() - poll)
        if previous_poll is not None:
            longest_period = max(longest_period, poll - previous_poll)
        growth = max(0.0, rss_mb - previous_rss) if previous_rss is not None else 0.0
        projected_rss = rss_mb + growth
        tripped = running and projected_rss >= rss_threshold_mb
        if not observation or tripped or rss_mb > peak:
            peak = max(peak, rss_mb)
            observation = dict(
                measured_tree=_RSS_MEASURED_TREE,
                process_tree_rss_mb=round(rss_mb, 1),
                process_tree_peak_rss_mb=round(peak, 1),
                parent_rss_mb=round(snapshot.rss_by_pid.get(caller_pid, 0.0), 1),
                worker_tree_rss_mb=round(snapshot.subtree_rss_mb(proc.pid), 1),
                **cgroup_sample,
            )
            longest_period = max(longest_period, time.monotonic() - poll)
        if tripped:
            observation["projected_rss_mb"] = round(projected_rss, 1)
            _stop_extraction_worker_tree(proc)
            break
        if not running:
            break
        previous_rss, previous_poll = rss_mb, poll
        proc.join(timeout=_RSS_GUARD_POLL_SECONDS)
    if not tripped:
        proc.join()
    observation["rss_sample_ms"] = round(longest_read * 1000, 2)
    if max(longest_period, longest_read) >= 2 * _RSS_GUARD_POLL_SECONDS:
        observation["effective_poll_ms"] = round(max(longest_period, longest_read) * 1000, 2)
    return tripped, observation


def _serialize_worker_failure(exc, *, traceback_only=False):
    """Capture a traceback, optionally with the publication exception envelope.

    Group workers retain their existing forensic receipt schema and request only
    the traceback; publication workers also need an exception round trip.
    """
    import pickle
    import traceback

    trace = traceback.format_exc()
    if traceback_only:
        return trace
    error_type = type(exc)
    qualified = f"{error_type.__module__}.{error_type.__qualname__}"
    code = None
    for name in ("reason_code", "code", "guard_code", "failure_class"):
        try:
            candidate = getattr(exc, name, None)
        except Exception:
            continue
        if isinstance(candidate, (str, int)) and candidate != "":
            # Strip custom subclass state so the fallback remains picklable.
            code = str(candidate) if isinstance(candidate, str) else int(candidate)
            break
    fallback = (qualified, str(exc), code, trace)
    try:
        packed_error = pickle.dumps((error_type, exc.args, vars(exc)))
        pickle.loads(packed_error)
    except Exception:
        packed_error = None
    return packed_error, fallback


def _guarded_publication_worker(operation, size, directory, budget_mb, stop_bound, data_path):
    import pickle

    try:
        _prepare_budgeted_worker_directory(str(directory))
        _extract_worker_env_setup(data_path, budget_mb, stop_bound=stop_bound)
        payload = pickle.dumps((True, operation(size, directory)))
    except Exception as exc:
        payload = pickle.dumps((False, _serialize_worker_failure(exc)))
    with (directory / "result.pickle").open("wb") as handle:
        handle.write(payload)


def run_guarded_extraction(
    operation, *, database, module, cohort_size, batch_size, budget, data_path,
    publish, cancelled=None, stop_bound=False,
):
    """Run one publication attempt in an isolated worker and commit only on success.

    The operation writes private files and returns compact publication metadata.
    The parent retains the destination, cancellation and publication authority.
    """
    import multiprocessing as mp
    import pickle
    from tempfile import TemporaryDirectory

    stop_bound = stop_bound or _stop_bound_execution(database, (module,), cohort_size, budget.budget_mb)
    size = batch_size
    planning_available_mb = getattr(budget, "planning_available_mb", None)
    if stop_bound and planning_available_mb is not None:
        size = plan_extraction_resources(
            database, (module,), cohort_size, requested_batch_size=batch_size,
            available_memory_mb=planning_available_mb, stop_bound=True,
        ).batch_size
    threshold = _rss_threshold(budget.budget_mb, stop_bound=stop_bound)
    limits = _resource_budget_execution_limits(budget.budget_mb, stop_bound=stop_bound)
    context = _get_extraction_mp_context(mp)
    downgrades = []
    peak = {}
    spill_parent = os.environ.get("EASYICU_DUCKDB_TEMP_DIR")
    if spill_parent:
        spill_parent = Path(spill_parent).expanduser().resolve()
        spill_parent.mkdir(parents=True, exist_ok=True)
    while True:
        if cancelled is not None and cancelled():
            raise ExtractionWorkerCancelled
        with TemporaryDirectory(prefix="easyicu_guard_", dir=spill_parent) as tmp:
            directory = Path(tmp)
            proc = context.Process(
                target=_guarded_publication_worker,
                args=(operation, size, directory, budget.budget_mb, stop_bound, data_path),
                daemon=False,
            )
            _start_extraction_worker(proc, limits)
            try:
                tripped, observation = _join_extraction_worker(proc, threshold, cancelled=cancelled)
                if observation.get("process_tree_peak_rss_mb", 0) >= peak.get("process_tree_peak_rss_mb", 0):
                    peak = observation
                receipt = {
                    **peak,
                    "measured_tree": _RSS_MEASURED_TREE,
                    "threshold_mb": threshold,
                    "resource_execution_limits": limits,
                    "downgrades": downgrades,
                    "final_batch_size": size,
                }
                if tripped:
                    if size <= _RSS_GUARD_BATCH_FLOOR:
                        reason = "resource_budget_rss_floor_exhausted"
                        raise ExtractionResourceBudgetExceeded(
                            module, reason, size, {**receipt, "guard_code": reason},
                        )
                    next_size = _rss_retry_batch_size(
                        size, threshold, observation["process_tree_peak_rss_mb"],
                        first_retry=not downgrades,
                    )
                    downgrades.append(_rss_downgrade_event(size, next_size, threshold, observation))
                    size = next_size
                    continue
                if proc.exitcode != 0 or not (directory / "result.pickle").is_file():
                    raise ExtractionWorkerExitError(module, proc.exitcode, tripped)
                with (directory / "result.pickle").open("rb") as handle:
                    ok, value = pickle.load(handle)
                if not ok:
                    packed_error, fallback = value
                    try:
                        if packed_error is None:
                            raise ValueError("unserializable worker exception")
                        error_type, args, fields = pickle.loads(packed_error)
                        error = error_type.__new__(error_type, *args)
                        BaseException.__init__(error, *args)
                        vars(error).update(fields)
                        error.worker_traceback = fallback[3]
                        error.add_note(fallback[3])
                    except Exception:
                        error = ExtractionWorkerError(*fallback)
                    raise error
                publish(directory, value)
                receipt["guard_code"] = (
                    _RSS_DOWNGRADE_REASON if downgrades else "resource_budget_rss_monitored"
                )
                return value, receipt
            finally:
                if proc.exitcode is None:
                    _stop_extraction_worker_tree(proc)
                proc.close()


class _RSSPeakSampler:
    """Low-overhead module/batch RSS sampler used for adaptive planning."""

    def __init__(self, interval_seconds: float = 0.05):
        self.interval_seconds = max(0.01, float(interval_seconds))
        self.start_rss_mb = 0.0
        self.peak_rss_mb = 0.0
        self.available_memory_mb_at_start = 0.0
        self._stop_event = None
        self._thread = None

    def _sample(self) -> None:
        self.peak_rss_mb = max(self.peak_rss_mb, _process_tree_rss_mb())

    def _run(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.wait(self.interval_seconds):
            self._sample()

    def start(self):
        import threading

        self.start_rss_mb = _process_tree_rss_mb()
        self.peak_rss_mb = self.start_rss_mb
        self.available_memory_mb_at_start = _available_memory_mb()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="easyicu-rss-sampler",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> Dict[str, float]:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.2, self.interval_seconds * 3))
        self._sample()
        return {
            "start_rss_mb": round(self.start_rss_mb, 1),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "peak_working_set_mb": round(
                max(0.0, self.peak_rss_mb - self.start_rss_mb),
                1,
            ),
            "available_memory_mb_at_start": round(
                self.available_memory_mb_at_start,
                1,
            ),
        }


def _adapt_stream_batch_size_from_first_batch(
    current_batch_size: int,
    *,
    observed_working_set_mb: float,
    available_memory_mb: float,
    remaining_patients: int,
) -> int:
    """Scale later batches from the first batch's measured working set.

    The same reserve contract used for launch planning remains in force.
    Growth is capped at the production-proven 67k and rounded to 5k, except
    that the exact 67k cap remains reachable.  A failed/too-small measurement
    leaves the original plan unchanged.
    """
    current = max(1, int(current_batch_size))
    remaining = max(0, int(remaining_patients))
    observed = max(0.0, float(observed_working_set_mb))
    available = max(0.0, float(available_memory_mb))
    if remaining <= 0 or observed < 64.0 or available <= 0:
        return min(current, remaining) if remaining else current

    reserve = max(
        float(_STREAM_BATCH_MIN_RESERVE_MB),
        available * _STREAM_BATCH_RESERVE_FRACTION,
    )
    usable = max(0.0, available - reserve)
    if usable <= 0:
        return min(current, remaining)

    measured_capacity = int(current * usable / observed)
    if measured_capacity >= _STREAM_BATCH_MAX:
        planned = _STREAM_BATCH_MAX
    else:
        planned = (measured_capacity // _STREAM_BATCH_QUANTUM) * _STREAM_BATCH_QUANTUM
        planned = max(_STREAM_BATCH_MIN, planned)
    planned = min(_STREAM_BATCH_MAX, planned)
    return min(planned, remaining)


def _resolve_stream_batch_size(
    database: str,
    num_patients: int,
    requested_batch_size: Optional[int] = None,
    *,
    available_memory_mb: Optional[float] = None,
    modules: Optional[Sequence[str]] = None,
) -> int:
    """Choose a streamed-export batch from *currently available* memory.

    Total RAM is not a sufficient safety signal on a laptop: a nominal 16 GB
    machine may have only 8 GB available while an IDE, browser, or another
    analysis is open.  Explicit user choices always win.

    Automatic batches reserve 25% of currently available memory (at least
    2 GiB), then combine the generic 0.15-MiB-per-stay capacity with a
    conservative database calibration from the latest full-six run.  The
    initial pilot is rounded down, bounded to 5k--67k stays, and then resized
    from each module's first measured working set.  This preserves large
    batches where measurements support them without a fixed 10k tier.

    Below 24 GiB available memory, MIMIC-III, MIMIC-IV and AUMC cannot use an
    unmeasured one-shot fast path.  Lower-risk calibrated cohorts such as SIC
    and HiRID may remain one-shot when their conservative full-cohort peak fits
    the post-reserve budget.  When the high-risk guard alone requires a split,
    it starts from an even half rather than manufacturing a tiny residual
    batch.  Streamed cohorts are interleaved across the source-order range
    before chunking so a dense late eICU era is not concentrated into the
    final batch.  Explicit user choices remain authoritative.
    """

    total = int(num_patients)
    if total <= 0:
        raise ValueError("num_patients must be positive")

    if requested_batch_size is not None:
        requested = int(requested_batch_size)
        if requested <= 0:
            raise ValueError("batch_size must be positive")
        return min(requested, total)

    if available_memory_mb is None:
        from ..runtime.memory_manager import get_available_memory_mb

        available_memory_mb = get_available_memory_mb()
    available = max(0.0, float(available_memory_mb))

    stop_bound_mb = _dominant_oneshot_stop_bound_mb(database, modules or (), total)
    if stop_bound_mb:
        usable_mb = available * _RSS_GUARD_STOP_BOUND_BUDGET_FRACTION
        pilot = int(_STOP_BOUND_PILOT_MAX_STAYS * min(1.0, usable_mb / stop_bound_mb))
        measured_batch = _measured_batch_recommendation(database, modules, total)
        if measured_batch is not None:
            pilot = min(pilot, measured_batch[0])
        return max(1, min(pilot, total - 1))

    measured_requirement = _measured_oneshot_requirement(
        database,
        modules,
        total,
    )
    if (
        measured_requirement is not None
        and available >= measured_requirement[0]
    ):
        return total
    if measured_requirement is not None and available < measured_requirement[0]:
        if total <= _STREAM_BATCH_MIN and _normalise_stream_database(database) != "eicu":
            return total
        from ..runtime.memory_manager import MAX_EXTRACT_CHUNKS

        required_mb = measured_requirement[0]
        required_chunks = (
            MAX_EXTRACT_CHUNKS
            if available <= 0
            else int(required_mb / available)
            + (1 if required_mb % available else 0)
        )
        # One-shot has already failed the threshold.  Use the fewest patient
        # partitions supported by the measured ratio, while preserving the
        # global <=3-scan speed contract.
        planned_chunks = max(2, min(MAX_EXTRACT_CHUNKS, required_chunks))
        batch_size = (total + planned_chunks - 1) // planned_chunks
        if total <= _STREAM_CALIBRATION_QUANTUM:
            return batch_size
        batch_size = (
            (batch_size + _STREAM_CALIBRATION_QUANTUM - 1)
            // _STREAM_CALIBRATION_QUANTUM
            * _STREAM_CALIBRATION_QUANTUM
        )
        return min(batch_size, total)

    measured_batch = _measured_batch_recommendation(
        database,
        modules,
        total,
    )
    if measured_batch is not None:
        recommended_batch, required_mb, _, full_cohort_required_mb = measured_batch
        if available >= required_mb:
            return _scale_measured_batch_above_baseline(
                recommended_batch,
                required_mb,
                available,
                total,
                full_cohort_required_mb,
            )
        scaled_capacity = recommended_batch * available / max(1.0, required_mb)
        return min(
            recommended_batch,
            _quantize_stream_capacity(
                scaled_capacity,
                _STREAM_BATCH_QUANTUM,
            ),
        )

    reserve = max(
        float(_STREAM_BATCH_MIN_RESERVE_MB),
        available * _STREAM_BATCH_RESERVE_FRACTION,
    )
    usable = max(0.0, available - reserve)
    capacity = _quantize_stream_capacity(
        usable / _STREAM_BATCH_MB_PER_STAY,
        _STREAM_BATCH_QUANTUM,
    )

    calibration = _stream_calibration(database)
    calibrated_full_peak_mb = None
    if calibration is not None:
        reference_stays, reference_peak_mb = calibration
        calibrated_capacity = _quantize_stream_capacity(
            reference_stays * usable / max(1.0, float(reference_peak_mb)),
            _STREAM_CALIBRATION_QUANTUM,
        )
        capacity = min(capacity, calibrated_capacity)
        calibrated_full_peak_mb = (
            float(reference_peak_mb) * total / max(1, reference_stays)
        )

    guarded_unmeasured_one_shot = (
        measured_requirement is None
        and available < _STREAM_ONESHOT_MIN_AVAILABLE_MB
        and _normalise_stream_database(database)
        in _STREAM_UNMEASURED_ONESHOT_GUARD_DATABASES
    )
    if total <= ONESHOT_MAX_PATIENTS and not guarded_unmeasured_one_shot:
        if calibrated_full_peak_mb is None:
            one_shot_fits = capacity >= total
        else:
            one_shot_fits = calibrated_full_peak_mb <= usable
        if one_shot_fits:
            return total

    if guarded_unmeasured_one_shot and capacity >= total:
        capacity = (total + 1) // 2
    return min(capacity, total)


def plan_extraction_resources(
    database: str,
    modules: Sequence[str],
    num_patients: int,
    requested_batch_size: Optional[int] = None,
    *,
    available_memory_mb: Optional[float] = None,
    stop_bound: bool = False,
) -> ExtractionResourcePlan:
    """Choose a measured strategy, preferring one-shot when it fits.

    Automatic patient batching is a fallback only.  A fully measured module
    request runs one-shot whenever its measured process-tree peak plus 10%
    headroom fits currently available memory.  Adequate-memory decisions carry
    no advisory; only a degraded plan asks the user to free memory. Stop-bound
    planning caps both automatic and requested batch sizes before launch.
    """

    total = int(num_patients)
    selected_modules = tuple(dict.fromkeys(str(module) for module in modules))
    empty_frozen_cohort = total == 0 and selected_modules == (FIRST_IN_HOSP_FROZEN,)
    if total <= 0 and not empty_frozen_cohort:
        raise ValueError("num_patients must be positive")
    if not selected_modules:
        raise ValueError("modules must not be empty")
    available = (
        _available_memory_mb()
        if available_memory_mb is None
        else max(0.0, float(available_memory_mb))
    )
    if empty_frozen_cohort:
        return ExtractionResourcePlan(
            mode="one_shot",
            reason_code="empty_cohort",
            batch_size=0,
            available_memory_mb=available,
            required_available_memory_mb=None,
            measured_peak_rss_mb=None,
            modules=selected_modules,
        )
    batch_size = _resolve_stream_batch_size(
        database,
        total,
        requested_batch_size,
        available_memory_mb=available,
        modules=selected_modules,
    )
    planned_peak = None
    if stop_bound or _stop_bound_execution(database, selected_modules, total, available):
        batch_size, planned_peak = _apply_stop_bound_batch_headroom(
            database, selected_modules, total, batch_size, available,
        )
    mode = "one_shot" if batch_size >= total else "patient_batches"

    if requested_batch_size is not None:
        return ExtractionResourcePlan(
            mode=mode,
            reason_code="explicit_batch_size",
            batch_size=batch_size,
            available_memory_mb=available,
            required_available_memory_mb=None,
            measured_peak_rss_mb=None,
            modules=selected_modules,
            planned_peak_rss_mb=planned_peak,
        )

    stop_bound_mb = _dominant_oneshot_stop_bound_mb(database, selected_modules, total)
    if stop_bound_mb:
        normalized = _normalise_stream_database(database)
        profiles = {
            **_MEASURED_ONESHOT_PROFILES.get(normalized, {}),
            **_MEASURED_BATCH_PROFILES.get(normalized, {}),
        }
        fully_covered = all(
            total <= profiles.get(module, {}).get("cohort_stays", 0)
            or _dominant_oneshot_stop_bound_mb(database, (module,), total)
            for module in selected_modules
        )
        return ExtractionResourcePlan(
            mode=mode,
            reason_code=(
                "measured_profile_insufficient_memory" if fully_covered
                else "unmeasured_profile_memory_guard"
            ),
            batch_size=batch_size,
            available_memory_mb=available,
            required_available_memory_mb=None,
            measured_peak_rss_mb=None,
            modules=selected_modules,
            advisory=(
                f"The full-cohort one-shot was stopped at an observed lower bound "
                f"of {stop_bound_mb / 1024:.2f} GiB. EasyICU will start with patient batches."
            ),
            advisory_zh=(
                f"全队列 one-shot 在实测内存下界 {stop_bound_mb / 1024:.2f} GiB "
                "时停止。EasyICU 将从患者分批开始。"
            ),
            one_shot_stop_lower_bound_mb=stop_bound_mb,
            planned_peak_rss_mb=planned_peak,
        )

    measured_requirement = _measured_oneshot_requirement(
        database,
        selected_modules,
        total,
    )
    if measured_requirement is not None:
        required_mb, measured_peak_mb = measured_requirement
        if mode == "one_shot" or (planned_peak is not None and available >= required_mb):
            return ExtractionResourcePlan(
                mode=mode,
                reason_code=(
                    "measured_profile_fast_path" if mode == "one_shot"
                    else "stop_bound_batch_headroom"
                ),
                batch_size=batch_size,
                available_memory_mb=available,
                required_available_memory_mb=required_mb,
                measured_peak_rss_mb=measured_peak_mb,
                modules=selected_modules,
                planned_peak_rss_mb=planned_peak,
            )
        available_gib = available / 1024.0
        required_gib = required_mb / 1024.0
        return ExtractionResourcePlan(
            mode=mode,
            reason_code="measured_profile_insufficient_memory",
            batch_size=batch_size,
            available_memory_mb=available,
            required_available_memory_mb=required_mb,
            measured_peak_rss_mb=measured_peak_mb,
            modules=selected_modules,
            advisory=(
                f"Available memory {available_gib:.2f} GiB is below the measured "
                f"one-shot threshold {required_gib:.2f} GiB. EasyICU will use "
                "patient batches, which is slower. Close memory-heavy apps or "
                "free memory to restore the fastest mode."
            ),
            advisory_zh=(
                f"当前可用内存 {available_gib:.2f} GiB，低于本次提取的实测 "
                f"one-shot 门槛 {required_gib:.2f} GiB。EasyICU 将按患者分批，"
                "速度会变慢；关闭占内存程序或清理内存后可恢复最快模式。"
            ),
            planned_peak_rss_mb=planned_peak,
        )

    measured_batch = _measured_batch_recommendation(
        database,
        selected_modules,
        total,
    )
    if planned_peak is not None and measured_batch is not None:
        return ExtractionResourcePlan(
            mode=mode,
            reason_code=(
                "measured_profile_insufficient_memory"
                if available < measured_batch[1]
                else "measured_profile_fastest_safe_batch"
            ),
            batch_size=batch_size,
            available_memory_mb=available,
            required_available_memory_mb=measured_batch[1],
            measured_peak_rss_mb=measured_batch[2],
            modules=selected_modules,
            planned_peak_rss_mb=planned_peak,
        )
    if measured_batch is not None:
        recorded_batch, required_mb, measured_peak_mb, _ = measured_batch
        if available >= required_mb:
            scaled = batch_size > recorded_batch
            return ExtractionResourcePlan(
                mode=mode,
                reason_code=(
                    "measured_profile_scaled_one_shot"
                    if scaled and mode == "one_shot"
                    else (
                        "measured_profile_scaled_batch"
                        if scaled
                        else "measured_profile_fastest_safe_batch"
                    )
                ),
                batch_size=batch_size,
                available_memory_mb=available,
                required_available_memory_mb=required_mb,
                measured_peak_rss_mb=measured_peak_mb,
                modules=selected_modules,
            )
        available_gib = available / 1024.0
        required_gib = required_mb / 1024.0
        return ExtractionResourcePlan(
            mode=mode,
            reason_code="measured_profile_insufficient_memory",
            batch_size=batch_size,
            available_memory_mb=available,
            required_available_memory_mb=required_mb,
            measured_peak_rss_mb=measured_peak_mb,
            modules=selected_modules,
            advisory=(
                f"Available memory {available_gib:.2f} GiB is below the measured "
                f"recorded-batch threshold {required_gib:.2f} GiB. EasyICU will "
                "use smaller patient batches, which may be slower. Close memory-heavy "
                "apps or free memory to restore the recorded batch size."
            ),
            advisory_zh=(
                f"当前可用内存 {available_gib:.2f} GiB，低于已登记批次门槛 "
                f"{required_gib:.2f} GiB。EasyICU 将使用更小的患者批次，速度可能变慢；"
                "关闭占内存程序或清理内存后可恢复已验证批次；这不代表全局最快。"
            ),
        )

    required_mb = (
        float(_STREAM_ONESHOT_MIN_AVAILABLE_MB)
        if _normalise_stream_database(database)
        in _STREAM_UNMEASURED_ONESHOT_GUARD_DATABASES
        else None
    )
    if mode == "one_shot":
        return ExtractionResourcePlan(
            mode=mode,
            reason_code="calibrated_fast_path",
            batch_size=batch_size,
            available_memory_mb=available,
            required_available_memory_mb=required_mb,
            measured_peak_rss_mb=None,
            modules=selected_modules,
            planned_peak_rss_mb=planned_peak,
        )

    available_gib = available / 1024.0
    threshold_text = (
        f"{required_mb / 1024.0:.0f} GiB"
        if required_mb is not None
        else "the safe threshold"
    )
    threshold_text_zh = (
        f"{required_mb / 1024.0:.0f} GiB" if required_mb is not None else "安全门槛"
    )
    invalidated_modules = _invalidated_profile_modules(
        database,
        selected_modules,
    )
    reason_code = (
        "invalidated_profile_memory_guard"
        if invalidated_modules
        else "unmeasured_profile_memory_guard"
    )
    invalidation_text = (
        " Previous measurements were invalidated after a dependency or "
        "semantic change."
        if invalidated_modules
        else ""
    )
    invalidation_text_zh = (
        " 旧实测已因依赖或语义变更而失效。" if invalidated_modules else ""
    )
    return ExtractionResourcePlan(
        mode=mode,
        reason_code=reason_code,
        batch_size=batch_size,
        available_memory_mb=available,
        required_available_memory_mb=required_mb,
        measured_peak_rss_mb=None,
        modules=selected_modules,
        advisory=(
            f"Available memory is {available_gib:.2f} GiB; this module set has no "
            f"full-cohort measurement below {threshold_text}. EasyICU will use "
            f"patient batches, which is slower.{invalidation_text} Close "
            "memory-heavy apps or free "
            "memory before retrying the fastest mode."
        ),
        advisory_zh=(
            f"当前可用内存为 {available_gib:.2f} GiB；这组模块在 {threshold_text_zh} "
            "以下还没有全队列实测依据。EasyICU 将按患者分批，速度会变慢；"
            f"{invalidation_text_zh}"
            "关闭占内存程序或清理内存后可再尝试最快模式。"
        ),
        planned_peak_rss_mb=planned_peak,
    )


def plan_module_extraction_resources(
    database: str,
    modules: Sequence[str],
    num_patients: int,
    requested_batch_size: Optional[int] = None,
    *,
    available_memory_mb: Optional[float] = None,
    module_batch_sizes: Optional[Mapping[str, int]] = None,
    stop_bound: bool = False,
) -> Dict[str, ExtractionResourcePlan]:
    """Return the authoritative resource decision for every module.

    A database-level request may contain both measured one-shot modules and
    batch-only modules.  Returning one plan per isolated execution unit keeps
    the fast modules one-shot instead of inheriting the strictest batch in the
    request. A database-wide explicit override remains common to all units
    unless a more specific module override is supplied.
    """

    selected_modules = tuple(dict.fromkeys(str(module) for module in modules))
    if not selected_modules:
        raise ValueError("modules must not be empty")
    overrides = dict(module_batch_sizes or {})
    unknown_overrides = sorted(set(overrides) - set(selected_modules))
    if unknown_overrides:
        raise ValueError(
            f"module_batch_sizes names unselected modules: {unknown_overrides}"
        )
    for module, value in overrides.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"module_batch_sizes[{module!r}] must be a positive integer"
            )
    available = (
        _available_memory_mb()
        if available_memory_mb is None
        else max(0.0, float(available_memory_mb))
    )
    return {
        module: plan_extraction_resources(
            database,
            [module],
            num_patients,
            overrides.get(module, requested_batch_size),
            available_memory_mb=available,
            stop_bound=stop_bound,
        )
        for module in selected_modules
    }


def _partition_count(total: int, size: int) -> int:
    return (total + size - 1) // size if size else 0


def _plan_server_stream_batches(
    database: str, module: str, total: int, legacy: ExtractionResourcePlan,
    *, tier: str, usable_cores: int, worker_limit: int, threshold_mb: float,
) -> tuple[ExtractionResourcePlan, Optional[Dict]]:
    """Split the existing safe batch only if the caller tree can fund overlap."""
    if tier not in {"server", "high-performance"}:
        return legacy, None

    _, rss_per_stay = _stop_bound_batch_projection(
        _normalise_stream_database(database), module, total,
    )
    reserve = _STOP_BOUND_BATCH_RSS_RESERVE_MB
    target = min(threshold_mb, legacy.available_memory_mb * _STOP_BOUND_BATCH_RSS_TARGET_FRACTION)
    # Reserve room for the coordinator and the caller before allotting batch
    # working sets. Charge each fresh process its own fixed reserve.
    pool_budget = max(0.0, target - reserve)
    cpu_workers = min(usable_cores, worker_limit)
    possible_workers = min(cpu_workers, max(1, total // 2))
    # A half-sized pilot still does enough work to amortize starting a fresh
    # interpreter. Smaller cohorts can use two waves without this lower bound.
    useful_size = min(legacy.batch_size, max(1, total // (2 * possible_workers)), _STREAM_BATCH_MIN // 2)
    memory_workers = max(1, int(pool_budget // (reserve + useful_size * rss_per_stay)))
    workers = min(possible_workers, memory_workers)
    batch_size = legacy.batch_size
    if workers > 1:
        per_batch = pool_budget / workers
        batch_size = min(batch_size, max(1, total // (2 * workers)),
                         int((per_batch - reserve) / rss_per_stay))
        legacy = replace(
            legacy, mode="patient_batches", batch_size=batch_size,
            reason_code="server_stream_concurrency",
            planned_peak_rss_mb=reserve + workers * (reserve + batch_size * rss_per_stay),
        )
    batches = _partition_count(total, batch_size)
    factor = "cores"
    if memory_workers < possible_workers:
        factor = "memory"
    elif batches < 2 * workers or possible_workers < cpu_workers:
        factor = "batches"
    return legacy, {
        "expected_concurrency": min(workers, batches),
        "planned_batches": batches,
        "workers": workers,
        "usable_cores": usable_cores,
        "limiting_factor": factor,
    }


def _next_stream_retry_batch_size(current_batch_size: int) -> int:
    """Return the next bounded batch after one adaptive worker crash."""

    current = max(_STREAM_BATCH_MIN, int(current_batch_size))
    proposed = int(current * _STREAM_BATCH_RETRY_FACTOR)
    proposed = (proposed // _STREAM_BATCH_QUANTUM) * _STREAM_BATCH_QUANTUM
    if proposed >= current:
        proposed = current - _STREAM_BATCH_QUANTUM
    return max(_STREAM_BATCH_MIN, proposed)


def _next_oom_retry_batch_size(current_batch_size: int) -> int:
    """Half the batch after a killed worker, down to a single stay."""

    return max(1, int(current_batch_size) // 2)


def _exception_chain(exc: Optional[BaseException]) -> List[BaseException]:
    seen: List[BaseException] = []
    while exc is not None and all(exc is not other for other in seen):
        seen.append(exc)
        exc = exc.__cause__ or exc.__context__
    return seen


def _is_memory_exception(exc: Optional[BaseException]) -> bool:
    """True when ``exc`` or its cause chain is an out-of-memory exception.

    By type only: Python's ``MemoryError`` or DuckDB's
    ``OutOfMemoryException``. Message text is never read (a ``ValueError``
    whose message mentions ``bad_alloc`` is not a memory failure).
    """

    try:
        import duckdb

        duckdb_oom = (duckdb.OutOfMemoryException,)
    except (ImportError, AttributeError):
        duckdb_oom = ()
    for item in _exception_chain(exc):
        if isinstance(item, (MemoryError, *duckdb_oom)):
            return True
    return False


def _cgroup_memory_events_path() -> Optional[str]:
    """This process's cgroup v2 ``memory.events`` file, if there is one."""

    try:
        with open("/proc/self/cgroup", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    for line in lines:
        hierarchy, _, path = line.partition("::")
        if hierarchy == "0" and path:
            candidate = os.path.join("/sys/fs/cgroup", path.lstrip("/"), "memory.events")
            return candidate if os.path.exists(candidate) else None
    return None


def _cgroup_oom_kills() -> Optional[int]:
    """The cgroup's ``oom_kill`` counter, or None where none is readable."""

    path = _cgroup_memory_events_path()
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.partition(" ")
                if key == "oom_kill":
                    return int(value)
    except (OSError, ValueError):
        return None
    return None


def _oom_kill_delta(before: Optional[int], after: Optional[int]) -> Optional[int]:
    if before is None or after is None:
        return None
    return max(0, int(after) - int(before))


# Exit statuses of a worker stopped with no record of why: SIGKILL (-9 from
# multiprocessing, 137 from a shell) and Windows STATUS_NO_MEMORY
# (0xC0000017). A crash status such as 0xC0000409 (fail-fast) is not a kill.
_UNVERIFIED_KILL_EXIT_CODES = frozenset({-9, 137, 0xC0000017})
# SIGKILL as multiprocessing (-9) and a shell (137) report it: the only way
# the kernel OOM killer stops a process, so the only death a cgroup
# ``oom_kill`` increment can explain.
_SIGKILL_EXIT_CODES = frozenset({-9, 137})


def _host_reports_oom_kills() -> bool:
    """True where an OOM kill leaves evidence (a readable cgroup counter).

    Linux is evidence-only even without a readable cgroup v2 counter; macOS
    and Windows have no such counter.
    """

    import sys

    return _cgroup_oom_kills() is not None or sys.platform.startswith("linux")


def _host_total_memory_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024.0**2), 1)
    except Exception:
        return None


def _unverified_kill_retry_eligible(
    exit_code: object,
    failures: object,
    oom_kill_delta: Optional[int] = None,
) -> bool:
    """A bare kill on a host that cannot report OOM kills (lead-r13 #13 C).

    Such a kill may be memory pressure (macOS jetsam, Windows commit limit)
    but nothing proves it, so it earns one retry at half the batch, recorded
    as ``unverified_kill_retry``; a second one is ``worker_killed_unknown``.
    A worker that recorded an exception, or a host with a cgroup counter
    (Linux), never qualifies.
    """

    if _worker_memory_evidence(exit_code, failures, oom_kill_delta):
        return False
    for item in failures if isinstance(failures, list) else ():
        if isinstance(item, Mapping) and item.get("exception_type"):
            return False
    try:
        code = int(exit_code)
    except (TypeError, ValueError):
        return False
    if code not in _UNVERIFIED_KILL_EXIT_CODES:
        return False
    return not _host_reports_oom_kills()


def _unverified_kill_ledger_state(tmp_root: str, modules: Sequence[str]) -> Optional[str]:
    """What the modules' stream ledgers say about the unverified-kill retry.

    ``None``: no ledger used it (a ledger that does not exist has not);
    ``"used"``: a ledger records it; ``"stream_ledger_unreadable"``: a
    ledger exists but cannot be read or is not a ledger. The audit state is
    never swallowed into "unused" (lead-r13 D3 ledger reject policy): only
    ``FileNotFoundError`` means no ledger.
    """

    import json

    for module in modules:
        path = os.path.join(tmp_root, module, f".{module}.stream_ledger.json")
        try:
            with open(path, encoding="utf-8") as handle:
                ledger = json.load(handle)
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return "stream_ledger_unreadable"
        events = ledger.get("resume_events") if isinstance(ledger, dict) else None
        if not isinstance(ledger, dict) or not isinstance(events or [], list):
            return "stream_ledger_unreadable"
        for event in events or []:
            if not isinstance(event, dict):
                return "stream_ledger_unreadable"
            if event.get("kind") == "unverified_kill_retry":
                return "used"
    return None


def _ledgers_record_unverified_kill(tmp_root: str, modules: Sequence[str]) -> bool:
    """Whether the unverified-kill retry is spent: used, or unprovable."""

    return _unverified_kill_ledger_state(tmp_root, modules) is not None


def _record_unverified_kill_in_ledgers(held: Mapping[str, str], event: Mapping) -> None:
    """Add the group-level ``unverified_kill_retry`` to each held ledger."""

    import json

    for module, folder in held.items():
        path = Path(folder) / f".{module}.stream_ledger.json"
        ledger = json.loads(path.read_text(encoding="utf-8"))
        batches = list(ledger.get("batches") or [])
        ledger.setdefault("resume_events", []).append({
            **dict(event),
            "batch_index": len(batches) + 1,
            "start_offset": sum(int(b["stays"]) for b in batches),
        })
        ledger["pending_reason"] = "unverified_kill"
        _write_json_atomic(path, ledger)


# Exact recorded type names (``type(exc).__name__`` or a qualified name);
# compared by equality, never searched for in text.
_MEMORY_EXCEPTION_TYPE_NAMES = frozenset({
    "MemoryError",
    "OutOfMemoryException",
    "duckdb.OutOfMemoryException",
    "_duckdb.OutOfMemoryException",
})


def _worker_memory_evidence(
    exit_code: object,
    failures: object,
    oom_kill_delta: Optional[int] = None,
) -> Optional[str]:
    """Why a failed worker counts as out of memory, or None.

    Evidence only (lead-r13 B-RETRY):
    - ``memory_exception``: a failure record marks ``memory_exhausted`` (set
      from the exception type and cause chain when it was captured), or its
      recorded exception type is exactly a memory exception type;
    - ``oom_kill_event``: the worker was stopped by SIGKILL with no exception
      record, and the cgroup's ``oom_kill`` counter rose while it ran.
    A recorded non-memory exception always wins (lead-r13 D3-OOM-EVIDENCE):
    the counter belongs to the whole cgroup, so its increment may be another
    process's kill and never overrides what the worker itself recorded. The
    counter is read only for a death the OOM killer can cause (SIGKILL, the
    only signal it sends) that left no record of its own.
    An exit code alone (9, 137, a Windows status) and text in a traceback are
    not evidence; such a kill is ``worker_killed_unknown`` (see
    ``_worker_failure_class``) and is not retried as a memory failure.
    """

    records = [
        item for item in (failures if isinstance(failures, list) else ())
        if isinstance(item, Mapping)
    ]
    for item in records:
        if item.get("memory_exhausted") is True:
            return "memory_exception"
        if str(item.get("exception_type") or "") in _MEMORY_EXCEPTION_TYPE_NAMES:
            return "memory_exception"
    if any(item.get("exception_type") for item in records):
        return None
    try:
        sigkilled = int(exit_code) in _SIGKILL_EXIT_CODES
    except (TypeError, ValueError):
        sigkilled = False
    if sigkilled and oom_kill_delta:
        return "oom_kill_event"
    return None


def is_memory_exception(exc: Optional[BaseException]) -> bool:
    """Public form of the by-type memory test, for out-of-process drivers."""

    return _is_memory_exception(exc)


def worker_failure_is_memory(record: object) -> bool:
    """Whether a persisted worker failure record carries memory evidence.

    Reads the classification this module wrote (``failure_class``,
    ``memory_exhausted``, the exact exception type, an ``oom_kill_delta``);
    an exit status or traceback text alone is never evidence (B-RETRY).
    The rule is ``_worker_memory_evidence``'s, for every consumer (the
    re-extraction driver included; lead-r13 D4-DRIVER-OOM): a record's own
    non-memory exception wins over a stored ``out_of_memory`` class and over
    the shared cgroup counter, which classifies only an unrecorded SIGKILL.
    """

    if not isinstance(record, Mapping):
        return False
    try:
        delta = int(record["oom_kill_delta"]) if record.get("oom_kill_delta") is not None else None
    except (TypeError, ValueError):
        delta = None
    if _worker_memory_evidence(record.get("worker_exit_code"), [record], delta) is not None:
        return True
    if record.get("exception_type"):
        return False
    return record.get("failure_class") == "out_of_memory"


def _worker_failure_class(
    exit_code: object,
    failures: object,
    oom_kill_delta: Optional[int] = None,
) -> Optional[str]:
    """``out_of_memory`` / ``worker_killed_unknown`` / ``worker_failed``."""

    if _worker_memory_evidence(exit_code, failures, oom_kill_delta):
        return "out_of_memory"
    try:
        code = int(exit_code)
    except (TypeError, ValueError):
        return None
    if code == 0:
        return None
    # A signal kill (negative on POSIX, 128+N from a shell) without OOM
    # evidence: the cause is unknown, so it is reported, not retried smaller.
    if code < 0 or code == 143 or code in _UNVERIFIED_KILL_EXIT_CODES:
        return "worker_killed_unknown"
    return "worker_failed"


def _module_memory_errors(temp_root: str, modules: Sequence[str]) -> list[str]:
    """Modules whose worker finished but recorded an out-of-memory error.

    A module manifest carries ``memory_exhausted`` when a memory exception
    (by type, see ``_is_memory_exception``) stopped it; such a module is
    retried like a memory-killed worker. Error text is not read.
    """

    import json

    hits = []
    for module in modules:
        path = os.path.join(temp_root, module, "_manifest.json")
        try:
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, ValueError):
            continue
        if manifest.get("memory_exhausted") is True:
            hits.append(module)
    return hits


def _hold_resumable_module_dirs(tmp_root: str, modules: Sequence[str]) -> Dict[str, str]:
    """Move module folders holding a stream ledger out of ``tmp_root``.

    A memory-failed attempt's committed batches survive the removal of its
    temporary tree; the retry moves them into its own tree and continues
    after the last committed batch (``_stream_module_batches_to_parquet``).
    """

    import shutil
    import tempfile

    held: Dict[str, str] = {}
    for module in modules:
        folder = os.path.join(tmp_root, module)
        if not os.path.exists(os.path.join(folder, f".{module}.stream_ledger.json")):
            continue
        holder = tempfile.mkdtemp(prefix="easyicu_resume_")
        target = os.path.join(holder, module)
        shutil.move(folder, target)
        held[module] = target
    return held


def _crash_retry_batch_size(
    *,
    crashed: bool,
    stream_output_batches: bool,
    adaptive: bool,
    attempt: int,
    batch_size: int,
) -> Optional[tuple[int, str]]:
    """Next batch size after a killed module worker, or None to give up.

    A memory-killed worker that may stream (a streamed group, or a one-shot
    whose caller allowed streamed output) is retried with half the batch, down
    to a single stay, whatever the resource plan: the plan only sets the
    starting size, and published rows do not depend on the batch size.
    Adaptive runs keep their gentler step first and then halve.
    """

    if not (crashed and stream_output_batches):
        return None
    if (
        adaptive
        and attempt < _STREAM_BATCH_MAX_RETRIES
        and batch_size > _STREAM_BATCH_MIN
    ):
        return _next_stream_retry_batch_size(batch_size), "adaptive"
    if batch_size > 1:
        return _next_oom_retry_batch_size(batch_size), "halve_on_oom"
    return None


def _interleave_stream_patient_ids(
    patient_ids: List,
    batch_size: int,
) -> tuple[List, int]:
    """Deterministically spread source-order density across streamed batches.

    eICU event density increases materially across the source-ordered stay
    list: the last sequential ~67k respiratory stays exceeded a 14-GiB cgroup
    even in a fresh process, while three equally sized interleaved slices fit.
    Concatenating ``ids[offset::planned_batches]`` preserves every identifier
    exactly once and keeps the requested full batch size, but makes each large
    chunk sample the complete source-order range.  This avoids both a skewed
    final OOM and the much slower fallback to many tiny batches.

    Row order is not part of the native Parquet semantic contract; the order
    here is deterministic for a deterministic input cohort and is recorded in
    module telemetry.
    """

    ids = list(patient_ids)
    size = int(batch_size)
    if size < 1:
        raise ValueError("stream batch_size must be positive")
    planned_batches = (len(ids) + size - 1) // size if ids else 0
    if planned_batches <= 1:
        return ids, planned_batches
    interleaved = [
        patient_id
        for offset in range(planned_batches)
        for patient_id in ids[offset::planned_batches]
    ]
    return interleaved, planned_batches


def _order_stream_patient_ids(
    patient_ids: List,
    batch_size: int,
    database: str,
) -> tuple[List, int, str]:
    """Contiguous stay batches in stay order, for every database.

    Physical layouts are sorted by the stay key (AUMC's admission-clustered
    row groups, the variable × stay-range layout and the single-key buckets'
    ``key, stay, time`` order), so a batch of consecutive stays lets DuckDB
    prune files and row groups; an interleaved batch spans the whole stay
    range and rescans every selected file. Published module files are sorted
    canonically, so the batch composition does not change published bytes.
    Ids that do not sort together (mixed types) keep their given order.
    """

    ids = list(patient_ids)
    size = int(batch_size)
    if size < 1:
        raise ValueError("stream batch_size must be positive")
    planned_batches = (len(ids) + size - 1) // size if ids else 0
    try:
        ordered = sorted(ids)
    except TypeError:
        ordered = ids
    return ordered, planned_batches, "stay_order_contiguous_prunable_v1"


def _get_extraction_mp_context(mp_module, *, platform_name: Optional[str] = None):
    """Resolve the extraction worker context with a cross-platform safe default.

    Extraction often follows Arrow/DuckDB conversion in the same Python
    process.  ``fork`` then copies native allocator and thread-pool state into
    the child: on a production eICU run this inherited about 30 GB of parent
    state, ran 32% slower, and produced a stale single-source MAP result for
    about 495,370 rows.  ``spawn`` starts every worker from a clean interpreter and
    is already the only supported Windows process model, so use it consistently
    on Windows, macOS, and Linux.

    ``EASYICU_MP_START_METHOD`` remains an explicit expert override (for
    example, a controlled Linux-only benchmark).  ``platform_name`` is retained
    for compatibility with callers/tests that exercise platform contracts.
    """

    del platform_name
    default_start_method = "spawn"
    start_method = (
        os.environ.get("EASYICU_MP_START_METHOD", default_start_method).strip().lower()
    )
    available = mp_module.get_all_start_methods()
    if start_method not in available:
        raise ValueError(
            f"unsupported EASYICU_MP_START_METHOD={start_method!r}; "
            f"available methods: {available}"
        )
    return mp_module.get_context(start_method)


_EXTRACTION_SPAWN_LOCK = RLock()
_NATIVE_THREAD_ENV = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS",
)


def _start_extraction_worker(
    process, limits, *, stream_attempt=None, cpu_slot=None, coordinator=False,
):
    """Pass native pool limits to spawn before it imports the caller's main."""
    env = {}
    threads = None
    # Expert fork/forkserver overrides may have inherited native pool state.
    if getattr(process, "_start_method", None) == "spawn":
        if limits is None:
            from ..runtime.parallel_config import get_global_config

            default = max(1, min(_RESOURCE_BUDGET_MAX_ENGINE_THREADS, get_global_config().max_workers))
            arrow = _worker_engine_threads("EASYICU_ARROW_THREADS", default)
            duckdb = _worker_engine_threads("EASYICU_DUCKDB_THREADS", default)
        else:
            arrow = limits["arrow_threads"]
            duckdb = limits["duckdb_threads"]
        threads = max(arrow, duckdb)
        env.update(dict.fromkeys(_NATIVE_THREAD_ENV, str(threads)))
        env.update(ARROW_IO_THREADS=str(arrow), EASYICU_EXTRACTION_WORKER_THREADS=str(threads))
    if cpu_slot is not None:
        env.update(
            EASYICU_PARALLEL_MAX_WORKERS="1",
            EASYICU_ARROW_THREADS=str(limits["arrow_threads"]),
            EASYICU_DUCKDB_THREADS=str(limits["duckdb_threads"]),
            EASYICU_DUCKDB_MEMORY_LIMIT=f'{limits["duckdb_memory_limit_mb"]}MB',
            EASYICU_CACHE_BUDGET_MB=str(limits["resolver_cache_budget_mb"]),
        )
    if stream_attempt is not None:
        env["FORMAL_STREAM_ATTEMPT"] = stream_attempt
    if not env:
        process.start()
        return
    # multiprocessing.Process.start does not take an environment argument.
    with _EXTRACTION_SPAWN_LOCK:
        previous = {name: os.environ.get(name) for name in env}
        os.environ.update(env)
        affinity = None
        try:
            if threads is not None and not coordinator:
                affinity = _limit_spawn_cpu_affinity(threads, cpu_slot=cpu_slot)
            process.start()
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            if affinity is not None:
                os.sched_setaffinity(0, affinity)


def _limit_spawn_cpu_affinity(threads: int, *, cpu_slot=None) -> Optional[set[int]]:
    # Pools can do work concurrently. On Linux the spawn inherits the
    # launching thread's mask, which bounds the combined CPU of its tree.
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return None
    allowed = os.sched_getaffinity(0)
    if len(allowed) <= threads:
        return None
    cpus = sorted(allowed)
    start = get_native_id() % len(cpus) if cpu_slot is None else cpu_slot * threads
    os.sched_setaffinity(0, {cpus[(start + i) % len(cpus)] for i in range(threads)})
    return allowed


def _worker_engine_threads(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


# 特殊概念 — 需要专用加载函数而非 load_concepts
_SPECIAL_CONCEPT_MODULES = {"sepsis3_sofa1", "sepsis3_sofa2"}

# 已知数据库路径映射（可被 data_paths 参数或环境变量 EASYICU_DATA_PATH 覆盖）
# 默认使用环境变量中的数据根目录
_DEFAULT_DB_PATH_CACHE: Dict[str, str] = {}


def _get_default_db_path(database: str) -> Optional[str]:
    """惰性解析单个数据库的默认路径（按需，带缓存）。

    旧实现在 import api.py 时就为全部 6 个库递归扫描目录。
    在慢速 FUSE 挂载上，每个 os.listdir 要数秒，且每个提取子进程
    import 时都重复付出这笔开销。改为按需解析、只扫描真正用到的库。
    """
    if database in _DEFAULT_DB_PATH_CACHE:
        return _DEFAULT_DB_PATH_CACHE[database]
    _root = os.environ.get("EASYICU_DATA_PATH", "")
    if not _root:
        return None
    try:
        from easyicu.io.data_paths import find_database_path

        path = find_database_path(_root, database)
    except ImportError:
        path = os.path.join(_root, database)
    _DEFAULT_DB_PATH_CACHE[database] = path
    return path


def _build_default_db_paths() -> Dict[str, str]:
    """解析全部 6 个数据库的默认路径（仅 extract_all_databases 使用）。"""
    return {
        db: p
        for db in ["sic", "aumc", "hirid", "mimic", "miiv", "eicu"]
        if (p := _get_default_db_path(db)) is not None
    }


# 特殊模块（Sepsis-3）在分组临时目录下的输出子目录名
_SPECIAL_OUTPUT_DIRNAME = "_special"


def _extract_worker_env_setup(
    data_path: str,
    resource_budget_mb: Optional[float] = None,
    *,
    max_workers: Optional[int] = None,
    stop_bound: bool = False,
) -> None:
    """提取子进程入口的共享环境准备。

    常规模块 worker 退出后由 OS 回收内存，所以 ``load_concepts`` 自身保持
    in-process，避免其旧式内部 fork 重读共享源表。只有经过实测登记的外层流式
    模块会由导出器显式为每个患者批次创建一个全新 spawn worker；其子 worker
    内部仍然是 in-process。这两个层级不能混淆。
    """
    import os
    import sys

    os.environ.setdefault("EASYICU_DATA_PATH", data_path)
    os.environ.setdefault("EASYICU_FORCE_INPROCESS_BATCH", "1")
    if resource_budget_mb is not None:
        limits = _resource_budget_execution_limits(
            resource_budget_mb, max_workers=max_workers, stop_bound=stop_bound,
        )
        os.environ["EASYICU_RESOURCE_BUDGET_MB"] = str(
            limits["resource_budget_mb"]
        )
        os.environ["EASYICU_OVERRIDE_MEMORY_GB"] = str(
            limits["modeled_total_memory_gb"]
        )
        os.environ["EASYICU_PARALLEL_MAX_WORKERS"] = str(
            limits["parallel_max_workers"]
        )
        os.environ["EASYICU_ARROW_THREADS"] = str(limits["arrow_threads"])
        os.environ["EASYICU_DUCKDB_THREADS"] = str(limits["duckdb_threads"])
        os.environ["EASYICU_DUCKDB_MEMORY_LIMIT"] = (
            f"{limits['duckdb_memory_limit_mb']}MB"
        )
        os.environ["EASYICU_CACHE_BUDGET_MB"] = str(
            limits["resolver_cache_budget_mb"]
        )
        if stop_bound:
            os.environ["EASYICU_WIDE_COLUMN_BATCH_SIZE"] = str(limits["wide_column_batch_size"])
        # A compatibility caller may invoke worker setup after importing the
        # cached planner.  Reset it so the explicit contract, not an earlier
        # host-sized decision, owns all subsequent loader choices.
        try:
            from ..runtime.parallel_config import reset_global_config

            reset_global_config()
        except Exception:
            pass
    elif max_workers is not None:
        limits = _cpu_execution_limits(max(1, int(max_workers)), max_workers=max_workers)
        for name, field in (
            ("EASYICU_PARALLEL_MAX_WORKERS", "parallel_max_workers"),
            ("EASYICU_ARROW_THREADS", "arrow_threads"),
            ("EASYICU_DUCKDB_THREADS", "duckdb_threads"),
        ):
            os.environ[name] = str(limits[field])
        from ..runtime.parallel_config import reset_global_config

        reset_global_config()
    spawned = "EASYICU_EXTRACTION_WORKER_THREADS" in os.environ
    if spawned or resource_budget_mb is not None or max_workers is not None:
        # Arrow has process-wide CPU and I/O pools, also used outside the
        # datasource scanner.  Apply the worker lever before batch processing.
        import pyarrow as pa

        arrow_threads = _worker_engine_threads(
            "EASYICU_ARROW_THREADS", int(os.environ.get("ARROW_IO_THREADS", "1")) if spawned else 1,
        )
        if pa.cpu_count() != arrow_threads:
            pa.set_cpu_count(arrow_threads)
        if pa.io_thread_count() != arrow_threads:
            pa.set_io_thread_count(arrow_threads)
    _src_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)


def _prepare_budgeted_worker_directory(output_root: str) -> None:
    import multiprocessing as mp
    import tempfile

    if mp.parent_process() is not None:
        if os.name == "posix":
            os.setsid()
        # The owner can remove partial publications and spill after a stop.
        os.environ["TMPDIR"] = tempfile.tempdir = output_root
        os.environ["EASYICU_DUCKDB_TEMP_DIR"] = output_root


# ─────────────────────────────────────────────────────────────────────────────
# Concept-bounds enforcement (physiological plausibility clamp)
# ─────────────────────────────────────────────────────────────────────────────
# R ricu applies `clamp_var` (out-of-range raw value → NA) BEFORE hourly
# aggregation, then `filter_bounds` after. EasyICU's DuckDB aggregation path
# (`load_bucketed_table_aggregated` / `_multi_aggregated` / `_wide_aggregated` in
# datasource.py) deliberately SKIPS the raw min/max WHERE-filter whenever a
# `value_transform` or an inline unit-convert is present (the raw column may be a
# different unit or VARCHAR — see datasource.py L3040-3049, 3108-3110), and the
# "post-agg filter_bounds handled in concept.py" step those comments defer to was
# never implemented (there is no concept.py and no filter_bounds anywhere in the
# package). `_filter_concept_data` (load_concepts.py:1142) enforces min/max but is
# only reached by the deprecated interactive loader, NOT the batch-export path.
# Net effect: declared concept `min`/`max` in concept-dict.json are NOT enforced
# for numeric concepts in `extract_database`, so gross source errors survive into
# the export (observed in mimiciv: hr 1e7, map 9e6, sbp 1e6, resp 7e6, spo2 9.9e6,
# peep 8.77e6, glu 1.28e6, wbc 1e6, lact 1.28e6). This is the single
# post-aggregation enforcement point for the LONG per-concept (`merge=False`)
# export: for each extracted concept it drops rows whose (post-conversion,
# target-unit) value lies outside the concept's declared [min, max]. NaN/missing
# and categorical (text-only) values are preserved. Idempotent — a no-op on data
# that is already within bounds.
_CONCEPT_BOUNDS_CACHE = None


_BOUNDS_METADATA_KEYS = (
    "rows_before",
    "bounds_dropped",
    "bounds_dropped_post_aggregation",
    "bounds_count_status",
    "bounds_raw_transformed_non_null",
    "bounds_bounded_transformed_non_null",
    "bounds_bounded_aggregate_non_null",
    "bounds_skipped",
    "bounds_status",
)


def _load_concept_bounds_map():
    """Return ``{concept_name: (min, max)}`` from the active concept dictionary.

    Only concepts with at least one finite declared bound are included. Bounds are
    in the concept's declared (target) unit, matching the post-conversion value the
    aggregation path produces. Cached after first load.
    """
    global _CONCEPT_BOUNDS_CACHE
    if _CONCEPT_BOUNDS_CACHE is not None:
        return _CONCEPT_BOUNDS_CACHE
    import os as _os
    import json as _json

    bounds = {}
    data_dir = _os.path.join(
        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
        "data",
    )
    dict_paths = [
        _os.path.join(data_dir, "concept-dict.json"),
        _os.path.join(data_dir, "sofa2-dict.json"),
    ]
    try:
        for dict_path in dict_paths:
            with open(dict_path) as _f:
                _d = _json.load(_f)
            for _name, _entry in _d.items():
                if not isinstance(_entry, dict):
                    continue
                _mn = _entry.get("min")
                _mx = _entry.get("max")
                _mn = float(_mn) if _mn is not None else None
                _mx = float(_mx) if _mx is not None else None
                if _mn is not None or _mx is not None:
                    bounds[_name] = (_mn, _mx)
    except Exception as exc:
        import warnings as _warnings

        _warnings.warn(
            f"Could not load concept bounds from {dict_path}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        bounds = {}
    _CONCEPT_BOUNDS_CACHE = bounds
    return bounds


def _bounds_metadata_from_manifest_info(info):
    """Subset persisted concept-bound audit fields from a worker manifest entry."""
    if not isinstance(info, dict):
        return {}
    return {k: info[k] for k in _BOUNDS_METADATA_KEYS if k in info}


def _attach_bounds_metadata(df, info):
    """Attach bounds audit metadata to an in-memory concept DataFrame."""
    meta = _bounds_metadata_from_manifest_info(info)
    if meta and hasattr(df, "attrs"):
        df.attrs["easyicu_bounds"] = meta
        for key, value in meta.items():
            df.attrs[f"easyicu_{key}"] = value
    return meta


def _concept_result_info(path, info):
    """Build the public output-dir concept entry, preserving bounds audit data."""
    out = {"path": path, "rows": info.get("rows", 0)}
    out.update(_bounds_metadata_from_manifest_info(info))
    return out


def _enforce_concept_bounds(df, concept_name):
    """Drop rows whose numeric value for ``concept_name`` is outside its declared
    [min, max]. The per-concept extraction DataFrame holds the value in a column
    named after the concept. NaN/missing and non-numeric (categorical) values are
    preserved. Returns ``(df, n_dropped)``.
    """
    import pandas as _pd

    if not isinstance(df, _pd.DataFrame) or concept_name not in df.columns:
        return df, 0
    bnd = _load_concept_bounds_map().get(concept_name)
    if bnd is None:
        return df, 0
    mn, mx = bnd
    v = _pd.to_numeric(df[concept_name], errors="coerce")
    numeric = v.notna()
    in_range = _pd.Series(True, index=df.index)
    if mn is not None:
        in_range &= v >= mn
    if mx is not None:
        in_range &= v <= mx
    # A median outside [min, max] used to skip enforcement as "probably another
    # unit" (sentinel -1); whether it skipped depended on the rows in the frame
    # (lead-r13 magnitude/format sweep #14). Values are dropped per row, as in
    # ricu, whatever else the frame holds (lead-r13 bounds ruling).
    # keep non-numeric/missing rows (NaN is "missing", not "out of range") and
    # numeric rows that are within [min, max]; drop only genuine out-of-range values.
    keep = (~numeric) | in_range
    n_drop = int((~keep).sum())
    if n_drop == 0:
        return df, 0
    return df.loc[keep].reset_index(drop=True), n_drop


def _module_parquet_columns(columns, concepts, *, include_missing=False):
    """Return stable context + catalog column order without touching payloads."""
    requested = _native_export_physical_value_columns(concepts)
    requested_set = set(requested)
    context_columns = [column for column in columns if column not in requested_set]
    concept_columns = (
        requested
        if include_missing
        else [column for column in requested if column in columns]
    )
    return context_columns + concept_columns


@lru_cache(maxsize=512)
def _module_arrow_storage_kind(concept: str) -> str:
    return _native_export_storage_kind(
        concept,
        load_dictionary(include_sofa2=True, source_name="sic"),
    )


def _module_arrow_null_type(concept: str, pyarrow_module):
    """Return the non-lossy physical type for an unavailable concept column."""
    kind = _module_arrow_storage_kind(str(concept))
    if kind == "boolean":
        return pyarrow_module.bool_()
    if kind == "string":
        return pyarrow_module.string()
    if kind == "int64":
        return pyarrow_module.int64()
    # Use float64 for a concept whose first observed batch is empty.  A later
    # float32 value can widen losslessly; choosing float32 here could silently
    # downcast a later high-precision producer.
    return pyarrow_module.float64()


_SOFA1_TIME_BASIS_KEY = b"easyicu.sofa1_component_time_basis"
_SOFA1_TIME_BASIS = b"sofa_score_rolled_components_v1"


def _require_sofa1_time_basis(schema) -> None:
    """Legacy point components cannot be relabelled as rolling score states."""
    if (schema.metadata or {}).get(_SOFA1_TIME_BASIS_KEY) != _SOFA1_TIME_BASIS:
        raise ValueError(
            "SOFA-1 component time basis is unverified; re-extract the total "
            "and rolled components together through the score module loader"
        )


def _module_arrow_table(
    frame,
    concepts,
    pyarrow_module,
    *,
    module: str,
    schema=None,
):
    """Create a stable module table, adding structural nulls only in Arrow."""
    table = pyarrow_module.Table.from_pandas(frame, preserve_index=False)
    if module == FIRST_IN_HOSP_FROZEN:
        import json

        from ..concept.thesis_support import FIRST_IN_HOSP_SOURCE_KEY

        lineage = json.dumps(frame.attrs["thesis_support"], sort_keys=True).encode()
        if schema is not None and (schema.metadata or {}).get(FIRST_IN_HOSP_SOURCE_KEY) != lineage:
            raise ValueError(f"{module}: source receipt changed across batches")
        table = table.replace_schema_metadata({
            **(table.schema.metadata or {}),
            FIRST_IN_HOSP_SOURCE_KEY: lineage,
        })
    if (
        module == "sofa1_score"
        and frame.attrs.get(_SOFA1_TIME_BASIS_KEY.decode()) == _SOFA1_TIME_BASIS.decode()
    ):
        table = table.replace_schema_metadata({
            **(table.schema.metadata or {}),
            _SOFA1_TIME_BASIS_KEY: _SOFA1_TIME_BASIS,
        })
    requested = _native_export_physical_value_columns(concepts)
    # Event-time companions are derived at the native-v2 publication boundary
    # from the event concept's source ``charttime``.  Do not invent an all-null
    # staging column when the concept loader has not supplied the companion
    # itself: doing so makes the final publisher believe that a real (but
    # entirely missing) owner column already exists, so it cannot preserve the
    # source event time before normalising the stay-level outcome axis to 0 h.
    #
    # SOFA-2 observed/available receipts are different: they are emitted by the
    # score owner in the extraction frame and remain part of the stable streamed
    # schema.  A genuinely owner-supplied event-time column is likewise kept.
    event_time_companions = set(_NATIVE_EXPORT_EVENT_TIME_COMPANIONS.values())
    requested = [
        concept
        for concept in requested
        if concept not in event_time_companions or concept in table.column_names
    ]
    requested_set = set(requested)

    # Every non-demographics module is longitudinal in the native-v2 physical
    # contract, even when a particular patient batch has no timestamped event.
    # If the first streamed batch omitted ``charttime``, its Arrow schema used
    # to omit it too; later batches were then projected onto that first schema
    # and their real timestamps were silently discarded.  Establish the time
    # field before the first writer schema is frozen and keep it float64 in all
    # batches, including an all-null first batch.
    if module != "demographics" and module not in STAY_GRAIN_SUPPORT_MODULES:
        if "charttime" not in table.column_names:
            identity_positions = [
                table.column_names.index(column)
                for column in _NATIVE_EXPORT_ID_COLUMNS
                if column in table.column_names
            ]
            insert_at = max(identity_positions, default=-1) + 1
            table = table.add_column(
                insert_at,
                pyarrow_module.field("charttime", pyarrow_module.float64()),
                pyarrow_module.nulls(len(table), type=pyarrow_module.float64()),
            )
        elif table.schema.field("charttime").type != pyarrow_module.float64():
            charttime_index = table.column_names.index("charttime")
            try:
                charttime = table.column("charttime").cast(pyarrow_module.float64())
            except (TypeError, ValueError, pyarrow_module.ArrowInvalid) as exc:
                raise ValueError(
                    "module charttime must be numeric ICU-relative hours"
                ) from exc
            table = table.set_column(
                charttime_index,
                pyarrow_module.field("charttime", pyarrow_module.float64()),
                charttime,
            )
    context_columns = [
        column for column in table.column_names if column not in requested_set
    ]

    if schema is None:
        for concept in requested:
            if concept in table.column_names:
                continue
            table = table.append_column(
                concept,
                pyarrow_module.nulls(
                    len(table),
                    type=_module_arrow_null_type(concept, pyarrow_module),
                ),
            )
        return table.select(context_columns + requested)

    for field in schema:
        if field.name not in table.column_names:
            table = table.append_column(
                field,
                pyarrow_module.nulls(len(table), type=field.type),
            )
    table = table.select(schema.names)
    if table.schema != schema:
        table = table.cast(schema)
    return table


def _normalise_module_frame_for_parquet(result, concepts, *, reorder=True):
    """Return one module frame in a stable, parquet-writable representation.

    ``reorder=False`` lets the Arrow writer reorder column references without
    copying the dense pandas payload.  The default behavior remains a
    canonically ordered DataFrame for other callers.
    """
    import pandas as pd

    if not isinstance(result, pd.DataFrame) or result.empty:
        return None

    # This function sits at the peak-RSS boundary: ``result`` is the complete
    # dense module frame and Arrow is about to wrap it for parquet output.
    # An unconditional ``copy()`` used to keep two full pandas payloads alive
    # at exactly that point.  Export owns the frame and never reuses it, so
    # preserve the original object when its columns are already canonical.
    # Copy only for the uncommon duplicate/reorder cases.
    if result.columns.duplicated().any():
        result = result.loc[:, ~result.columns.duplicated()].copy()

    # Dedicated concept loaders are routed through sets internally
    # (KDIGO/circulatory/comorbidity/microbiology).  Their insertion order is
    # therefore affected by PYTHONHASHSEED and used to change the physical
    # Parquet schema across fresh processes and operating systems.  The module
    # catalog is the export contract: keep identifier/time columns in their
    # established order, then place requested concepts in catalog order.
    ordered_columns = _module_parquet_columns(result.columns, concepts)
    if reorder and list(result.columns) != ordered_columns:
        result = result.loc[:, ordered_columns].copy()

    # Indicator concepts can arrive as bool/float/NA object columns.  Arrow
    # cannot write that mixed representation, while genuine text columns must
    # stay text.  A concept's declared value kind decides, never whether this
    # batch's cells happen to parse: a text concept whose batch holds only
    # numeric-looking codes stays text.  Owner sidecar columns outside the
    # dictionary keep the all-cells-parse rule.
    # A declared column's non-null cells that do not convert are counted
    # per concept (source "export"), never dropped silently (B-IMPLICIT-GATE).
    kinds = _declared_export_value_kinds()
    id_column = next((c for c in _NATIVE_EXPORT_ID_COLUMNS if c in result.columns), None)
    for column in result.columns:
        if result[column].dtype == object:
            kind = kinds.get(column)
            if kind == "text":
                continue
            numeric = pd.to_numeric(result[column], errors="coerce")
            if kind is not None:
                from ..source_bounds import record_series_coercion

                ids = result[id_column] if id_column is not None else None
                record_series_coercion(
                    database="export", concept=str(column), table="export",
                    stays=None if ids is None else ids.dropna().unique().tolist(),
                    original=result[column], converted=numeric, ids=ids,
                )
                result[column] = numeric
            elif bool((numeric.notna() | result[column].isna()).all()):
                result[column] = numeric
    return result


def _normalise_counted(result, concepts, *, reorder=True):
    """``_normalise_module_frame_for_parquet`` plus its non-numeric counts (bounds shape)."""
    with bounds_scope() as records:
        frame = _normalise_module_frame_for_parquet(result, concepts, reorder=reorder)
    with source_bounds_accounting("export_coercion"):
        return frame, bounds_totals(records)


@lru_cache(maxsize=1)
def _declared_export_value_kinds():
    """Declared value kind of every shipped concept, by concept name."""
    from ..concept.value_kind import declared_value_kind

    dictionary = load_dictionary(include_sofa2=True)
    return {name: declared_value_kind(dictionary[name], database="export") for name in dictionary.keys()}


def _release_stream_batch_memory(
    pyarrow_module,
    *,
    trim_native_allocator: bool = True,
) -> None:
    """Return released batch buffers to the host before the next large batch.

    ``gc.collect()`` drops Python references but Arrow's memory pool and glibc
    may retain the freed pages. Across three eICU batches that made RSS look
    cumulative even though each batch was bounded. Arrow exposes a portable
    release hook; Linux additionally benefits from ``malloc_trim``. macOS and
    Windows use only the portable hook.
    """
    import gc
    import sys

    # DuckDB keeps an in-memory connection per worker thread.  Clearing the
    # Python loader drops DataFrames, but it does not release DuckDB's buffer
    # manager; on the third eICU batch that residual allocation can be the
    # difference between a bounded 67k batch and a cgroup OOM.  Closing here is
    # safe because this function is called only at explicit streamed-batch
    # boundaries; the next query lazily opens a fresh connection.
    try:
        from ..datasource import _close_duckdb_connections

        _close_duckdb_connections()
    except Exception:
        pass
    gc.collect()
    try:
        pyarrow_module.default_memory_pool().release_unused()
    except Exception:
        pass
    if trim_native_allocator and sys.platform.startswith("linux"):
        try:
            import ctypes

            libc = ctypes.CDLL(None)
            malloc_trim = getattr(libc, "malloc_trim", None)
            if malloc_trim is not None:
                malloc_trim(0)
        except Exception:
            pass


_VITAL_STREAM_DERIVED_CONCEPTS = (
    "pulse_pressure",
    "shock_index",
    "modified_shock_index",
    "diastolic_shock_index",
)

# These exact database/module implementations retain large native allocator
# arenas after a completed patient batch.  Running every batch in a fresh
# spawned interpreter makes the process boundary, rather than allocator-
# specific trim heuristics, the memory-release contract.  Keep the scope tied
# to measured evidence: an eICU finding must not silently change another
# database's execution strategy.
_ISOLATED_STREAM_BATCH_TARGETS = frozenset(
    {
        # The 2026-09-14 full MIIV run completed demographics and outcome,
        # then crossed the 4-GiB cgroup ceiling inside other_scores. Its first
        # batch matched the 445-stay pilot, but successive batches retained
        # native allocator pages until the streamed writer was killed. A fresh
        # interpreter per batch makes the measured one-batch envelope real.
        ("miiv", "other_scores"),
        # The 2026-09-15 strict 8-GiB foundation run OOM-killed medications at
        # both 30k and 20k stays.  The module ran alone, and its 20k attempt
        # reached memory.max after earlier streamed partitions had completed.
        # Isolate each partition so native allocator residency cannot
        # accumulate across the five full-cohort batches.
        ("miiv", "medications"),
        ("eicu", "sofa2_score"),
        # The 2026-11-06 full eICU run at a 14-GiB cap (p7_full14) halved
        # circulatory from 50,000 to about 200 stays and vitals from 200,859 to
        # about 25,110 stays, and still hit the cap. About 430 batches completed
        # before each OOM whatever the batch size, so memory accumulated
        # across batches in the one worker (about 30-35 MB per batch) rather
        # than scaling with a batch's stays; full eICU needs more than 1,000
        # batches at about 200 stays. The single-batch profile for circulatory was
        # 6,173 MB at 50,000 stays, so a fresh interpreter per batch bounds
        # the peak by one batch.
        ("eicu", "circulatory"),
        ("eicu", "vitals"),
        # Stop-bound ventilator attempts need the same per-batch teardown.
        ("eicu", "ventilator"),
        # The current KDIGO/episode-bound implementation crossed 8 GiB when
        # the stale full-cohort profile admitted all about 200,860 stays at once.
        # A fresh interpreter per patient partition prevents native allocator
        # residency from accumulating across renal batches.
        ("eicu", "renal"),
        ("mimic", "renal"),
        ("miiv", "renal"),
        # Full-cohort AUMC respiratory boundary runs retained Arrow/native
        # allocator pages across successive batches: 8k, 7k and 6k all crossed
        # the same 7,447-MiB process-tree stop late in the run even though their
        # first-batch peaks fell from 5.43 GiB to 3.84 GiB. A fresh interpreter
        # per batch makes the measured batch boundary real instead of allowing
        # cumulative allocator residency to dominate it.
        ("aumc", "respiratory"),
    }
)

# Deferred merging keeps the Arrow writer out of the parent while a heavy
# isolated child is alive. eICU SOFA-2 keeps its established
# append-after-each-child schedule until separately measured.
_DEFERRED_STREAM_MERGE_TARGETS = frozenset(
    {
        ("aumc", "respiratory"),
        ("miiv", "medications"),
        ("eicu", "renal"),
        # Keep the extraction children's working set separate from assembly.
        ("eicu", "vitals"),
        ("eicu", "ventilator"),
        ("mimic", "renal"),
        ("miiv", "renal"),
    }
)


def _requires_isolated_stream_batch(database: str, module_name: str) -> bool:
    return (
        _normalise_stream_database(database),
        str(module_name),
    ) in _ISOLATED_STREAM_BATCH_TARGETS


def _clear_stream_loader_caches(loader) -> None:
    from ..concept.stay_tables import drop_stay_table_frames

    # The batch's stay-origin payload is dropped with its loaders; the run's
    # source binding stays, so later reads still verify against it.
    drop_stay_table_frames()
    if loader is None:
        # Streamed exports disable module grouping, so this helper normally
        # receives no explicitly shared loader.  ``load_concepts`` still owns
        # a process-global loader cache, however.  Returning here retained
        # cohort-scoped resolver state across patient batches; mixed
        # window/point concepts such as eICU ``dex`` then produced different
        # time grids for 45k versus 67k batches.
        from .concepts import clear_global_loader

        clear_global_loader()
        return
    try:
        loader.clear_cache()
        return
    except Exception:
        pass
    resolver = getattr(loader, "concept_resolver", None)
    if resolver is not None and hasattr(resolver, "drop_source_caches"):
        resolver.drop_source_caches()


def _attach_stream_derived_columns(base, addition, value_columns):
    """Attach derived values whose time keys are a subset of the base grid."""
    import numpy as np
    import pandas as pd

    if not isinstance(base, pd.DataFrame) or base.empty:
        return addition
    if not isinstance(addition, pd.DataFrame) or addition.empty:
        for column in value_columns:
            if column not in base.columns:
                base[column] = np.nan
        return base

    id_candidates = (
        "stay_id",
        "patientunitstayid",
        "icustay_id",
        "admissionid",
        "patientid",
        "CaseID",
    )
    key_columns = [
        column
        for column in (*id_candidates, "charttime")
        if column in base.columns and column in addition.columns
    ]
    if not key_columns or "charttime" not in key_columns:
        raise ValueError("streamed derived concept has no shared ICU time key")

    base_index = pd.MultiIndex.from_frame(base[key_columns])
    addition_index = pd.MultiIndex.from_frame(addition[key_columns])
    if not base_index.is_unique or not addition_index.is_unique:
        return base.merge(
            addition[key_columns + list(value_columns)],
            on=key_columns,
            how="outer",
            sort=False,
        )
    indexer = base_index.get_indexer(addition_index)
    if bool((indexer < 0).any()):
        return base.merge(
            addition[key_columns + list(value_columns)],
            on=key_columns,
            how="outer",
            sort=False,
        )

    for column in value_columns:
        values = np.full(len(base), np.nan, dtype="float64")
        if column in addition.columns:
            values[indexer] = pd.to_numeric(
                addition[column],
                errors="coerce",
            ).to_numpy()
        base[column] = values
    return base


def _native_charttime_axis(frame):
    """Publish a source-native time name (AUMC ``measuredat``) as ``charttime``.

    Without the R-compatible projection the loader keeps the source's time
    name, but its values are already ICU-relative hours; only the name changes.
    """
    if not isinstance(frame, pd.DataFrame) or "charttime" in frame.columns:
        return frame
    from ..concept.catalog import PREVIEW_TIME_COLUMNS

    native = [column for column in PREVIEW_TIME_COLUMNS if column in frame.columns]
    return frame.rename(columns={native[0]: "charttime"}) if len(native) == 1 else frame


def _load_module_concepts(load_concepts_fn, *, module_name: str, load_kwargs: Dict):
    """Load native observations and coherent SOFA callback components.

    Requesting the six component concepts separately returns point states.
    They must not overwrite the aggregate callback's trailing-window states
    before publication or the Sepsis delta calculation.
    """
    kwargs = dict(load_kwargs)
    concepts = list(kwargs["concepts"])
    if module_name in THESIS_SUPPORT_MODULES:
        from ..concept.thesis_support import load_thesis_support

        frame = load_thesis_support(
            module=module_name, database=kwargs["database"], data_path=kwargs["data_path"],
            patient_ids=kwargs.get("patient_ids"),
        )
        fields = frame.attrs["available_fields"]
        if not fields and module_name != FIRST_IN_HOSP_FROZEN:
            return None
        return frame.drop(columns=THESIS_SUPPORT_MODULES[module_name].keys() - set(fields))
    if module_name in STAY_LEVEL_SUPPORT_MODULES:
        from ..concept.support_exports import load_imv_first_episode, load_stay_identity

        kwargs.pop("concepts")
        if module_name == "stay_identity":
            return load_stay_identity(
                database=kwargs["database"], data_path=kwargs["data_path"],
                patient_ids=kwargs.get("patient_ids"),
            )
        kwargs.pop("merge", None)
        return load_imv_first_episode(load_concepts_fn, **kwargs)
    if module_name == PAO2_ARTERIAL_HOURLY_MIN:
        from ..concept.support_exports import load_pao2_arterial_hourly_min

        return load_pao2_arterial_hourly_min(
            load_concepts_fn, native_charttime_axis=_native_charttime_axis, **kwargs,
        )
    if module_name == "renal_urine_chem":
        # Native lab rows are observations, never a display grid. In SICdb
        # only the id_tbl flag is mapped; the display merge would fill an
        # unknown case with False. Exclude unmapped lab tables before merging
        # so the id-level flag retains its own grain and nullable meaning.
        dictionary = load_dictionary(source_name=kwargs["database"])

        def _is_mapped(name):
            # A derived concept (fena, feurea) has no own sources: it is mapped
            # when every input it is computed from is mapped.
            definition = dictionary[name]
            if definition.sub_concepts:
                return all(_is_mapped(sub) for sub in definition.sub_concepts)
            return kwargs["database"] in definition.sources

        mapped = [name for name in concepts if _is_mapped(name)]
        sink = kwargs.get("availability_sink")
        if sink is not None:
            # The excluded concepts are not loaded, so record them as the
            # resolver records any unmapped concept/database pair; the export
            # owner publishes its typed placeholder from that record.
            from ..concept.availability_signal import ConceptAvailabilityRecord

            for name in concepts:
                if name not in mapped:
                    sink[name] = ConceptAvailabilityRecord(
                        concept=name, database=kwargs["database"], reason="unmapped",
                        n_rows=0, note="No source is defined for this concept/database pair.",
                    )
        if not mapped:
            return pd.DataFrame()
        # An id-level flag and timed lab rows cannot share one merge axis
        # (SICdb maps both). Each grain is loaded on its own and keeps its own
        # rows: observations carry a charttime, the id-level flag none.
        id_level = [name for name in mapped if dictionary[name].target == "id_tbl"]
        groups = [g for g in ([n for n in mapped if n not in id_level], id_level) if g]
        frames = [_native_charttime_axis(load_concepts_fn(**{**kwargs, "concepts": g, "r_compatible": False}))
                  for g in groups]
        result = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True, sort=False)
        result = result.dropna(subset=mapped, how="all")
        if result.empty:
            # Zero-row concept frames are placed side by side rather than
            # merged on their keys: each keeps its own time column (MIMIC-III)
            # and its source's unit/sub-item column (eICU lab:
            # labmeasurenameinterface), so those names repeat. Publish keys
            # and concept values only, as a load with rows does; the dropped
            # columns hold no values.
            helpers = {
                column
                for name in mapped
                for source in dictionary[name].sources.get(kwargs["database"], [])
                for column in (getattr(source, "unit_var", None), getattr(source, "sub_var", None))
                if column and column not in mapped
            }
            result = result.loc[:, [c for c in result.columns if c not in helpers]]
            result = result.loc[:, ~result.columns.duplicated()]
            if "charttime" in result.columns:
                # The empty frames skipped time alignment, so charttime is
                # still a datetime. The published axis is ICU-relative hours;
                # an empty column has no value to convert.
                result = result.assign(charttime=pd.Series(dtype="float64"))
        return result
    score, components = {
        "sofa1_score": ("sofa", _SOFA1_COMPONENT_NAMES),
        "sofa2_score": ("sofa2", SOFA2_COMPONENT_NAMES),
    }.get(module_name, ("", ()))
    coherent_sofa = {score, *components}.issubset(concepts)
    if coherent_sofa:
        kwargs["concepts"] = [c for c in concepts if c not in components]
        kwargs["keep_components"] = True
        # The R-style display projection retains only requested concept names,
        # discarding the callback's companion organs. Native publication owns
        # identifier/schema normalization and can retain the full typed frame.
        kwargs["r_compatible"] = False
    result = load_concepts_fn(**kwargs)
    if coherent_sofa and isinstance(result, pd.DataFrame) and not result.empty:
        missing = {score, *components}.difference(result.columns)
        if missing:
            label = "SOFA-1" if score == "sofa" else "SOFA-2"
            raise ValueError(f"{label} aggregate callback omitted rolled components: {sorted(missing)}")
        if score == "sofa":
            result.attrs[_SOFA1_TIME_BASIS_KEY.decode()] = _SOFA1_TIME_BASIS.decode()
        else:
            result = with_sofa2_missingness_flag(result)
    return result


def _stream_batch_bounds_sidecar(part: Path) -> Path:
    """Where an isolated batch process leaves its bounds counts for the parent."""
    return Path(part).with_name(f".{Path(part).name}.bounds.json")


def _stream_batch_fill_sidecar(part: Path) -> Path:
    """Where an isolated batch process leaves its batch receipt for the parent.

    ``{"merge_empty_index_filled": [...], "loader_concepts": [...]}``: the
    concepts whose empty slice took the batch index, and the concepts the
    loader itself returned (before Arrow adds structural nulls). The optional
    ``typed_absence_reasons`` field carries the loader's reason codes.
    """
    return Path(part).with_name(f".{Path(part).name}.merge_fill.json")


def _load_stream_module_batch(
    load_concepts_fn,
    *,
    module_name: str,
    concepts: List[str],
    load_kwargs: Dict,
    patient_ids: Dict,
    loader,
    pyarrow_module,
):
    """Load one patient batch with bounded recursive-vitals intermediates."""
    requested_derived = [
        concept for concept in _VITAL_STREAM_DERIVED_CONCEPTS if concept in concepts
    ]
    if module_name != "vitals" or not requested_derived:
        return _load_module_concepts(
            load_concepts_fn,
            module_name=module_name,
            load_kwargs={**load_kwargs, "patient_ids": patient_ids},
        )

    base_concepts = [
        concept for concept in concepts if concept not in requested_derived
    ]
    base_kwargs = dict(load_kwargs)
    base_kwargs["concepts"] = base_concepts
    result = load_concepts_fn(**base_kwargs, patient_ids=patient_ids)

    for concept in requested_derived:
        _clear_stream_loader_caches(loader)
        _release_stream_batch_memory(pyarrow_module)
        derived_kwargs = dict(load_kwargs)
        derived_kwargs["concepts"] = [concept]
        derived = load_concepts_fn(
            **derived_kwargs,
            patient_ids=patient_ids,
        )
        result = _attach_stream_derived_columns(
            result,
            derived,
            [concept],
        )
        del derived
    _clear_stream_loader_caches(loader)
    _release_stream_batch_memory(pyarrow_module)
    return result


def _frozen_resolver_pool_config() -> Dict[str, object]:
    """This (parent) process's frozen pool configuration, handed to each worker."""
    from easyicu.resolver_pool import resolver_pool_config

    return resolver_pool_config()


def _write_isolated_stream_batch(
    module_name: str,
    concepts: List[str],
    load_kwargs: Dict,
    patient_ids: Dict,
    resolver_pool_config: Optional[Dict],
    stay_binding: Optional[Dict],
    destination: str,
) -> None:
    """Extract one patient batch and atomically write it from a fresh process.

    ``stay_binding`` is the parent run's source binding: this child's
    storage reads verify against it (``storage_binding``). It adopts the
    run's frozen ``resolver_pool_config`` like a module worker.
    """

    import os
    from pathlib import Path

    if resolver_pool_config is not None:
        from easyicu.resolver_pool import adopt_resolver_pool_config

        adopt_resolver_pool_config(resolver_pool_config)

    import pyarrow as pa
    import pyarrow.parquet as pq
    from easyicu import load_concepts as _lc

    data_path = str(load_kwargs.get("data_path") or "")
    _extract_worker_env_setup(data_path)
    target = Path(destination)
    partial = target.with_name(f".{target.name}.partial")
    if target.exists() or target.is_symlink() or partial.exists() or partial.is_symlink():
        raise ValueError(f"refusing stale isolated batch output: {target}")

    batch = None
    frame = None
    table = None
    # This batch's bounds counts go back to the parent beside its part, and
    # only when the batch succeeded (a killed child leaves none).
    bounds_sidecar = _stream_batch_bounds_sidecar(target)
    bounds_sidecar.unlink(missing_ok=True)
    fill_sidecar = _stream_batch_fill_sidecar(target)
    fill_sidecar.unlink(missing_ok=True)
    try:
        from ..storage_binding import binding_unit

        with binding_unit(stay_binding), bounds_scope() as bounds_records, merge_fill_scope() as batch_fills:
            batch = _load_stream_module_batch(
                _lc,
                module_name=module_name,
                concepts=concepts,
                load_kwargs=load_kwargs,
                patient_ids=patient_ids,
                loader=None,
                pyarrow_module=pa,
            )
        frame, export_counts = _normalise_counted(batch, concepts, reorder=False)
        receipt = {
            "merge_empty_index_filled": sorted(set(batch_fills)),
            "loader_concepts": [c for c in concepts if frame is not None and c in frame.columns],
        }
        absence_sink = load_kwargs.get("_typed_absence_sink")
        absence_codes = absence_sink.codes() if absence_sink is not None else {}
        if absence_codes:
            receipt["typed_absence_reasons"] = absence_codes
        if frame is None:
            _write_json_atomic(fill_sidecar, receipt)
            with source_bounds_accounting("isolated_batch_hand_off"):
                _write_json_atomic(
                    bounds_sidecar, merge_bounds_drops(bounds_totals(bounds_records), export_counts)
                )
            return
        id_col, requested_ids = next(iter(patient_ids.items()))
        if id_col in frame.columns:
            outside_batch = frame[id_col].notna() & ~frame[id_col].isin(requested_ids)
            if bool(outside_batch.any()):
                outside_count = int(frame.loc[outside_batch, id_col].nunique())
                raise ValueError(
                    f"{module_name}: isolated streamed batch returned "
                    f"{outside_count} {id_col} values outside the requested "
                    "patient partition"
                )
        table = _module_arrow_table(
            frame,
            concepts,
            pa,
            module=module_name,
        )
        pq.write_table(table, partial, compression="snappy")
        os.replace(partial, target)
        _write_json_atomic(fill_sidecar, receipt)
        with source_bounds_accounting("isolated_batch_hand_off"):
            _write_json_atomic(
                bounds_sidecar, merge_bounds_drops(bounds_totals(bounds_records), export_counts)
            )
    except BaseException as exc:
        # The parent classifies the exit from evidence, not from text: say
        # whether a memory exception (by type) stopped this child.
        _write_json_atomic(
            target.with_name(f".{target.name}.failure.json"),
            {
                "exception_type": type(exc).__name__,
                "memory_exhausted": _is_memory_exception(exc),
            },
        )
        raise
    finally:
        partial.unlink(missing_ok=True)
        del table, frame, batch
        _clear_stream_loader_caches(None)
        _release_stream_batch_memory(pa)


def _append_isolated_stream_batch(
    source: Path,
    *,
    writer,
    schema,
    pyarrow_module,
    parquet_module,
) -> int:
    """Append one child-produced file without materialising its full table."""

    parquet_file = parquet_module.ParquetFile(source)
    output_rows = int(parquet_file.metadata.num_rows)
    for record_batch in parquet_file.iter_batches(batch_size=64 * 1024):
        table = pyarrow_module.Table.from_batches([record_batch])
        # Match ``_module_arrow_table(..., schema=first_schema)`` without
        # converting this bounded Arrow batch back to pandas.  Later source
        # batches can omit context fields present in the first batch or expose
        # additional context fields that are not part of the frozen output
        # contract.
        for field in schema:
            if field.name not in table.column_names:
                table = table.append_column(
                    field,
                    pyarrow_module.nulls(len(table), type=field.type),
                )
        table = table.select(schema.names)
        if table.schema != schema:
            table = table.cast(schema)
        writer.write_table(table)
        del table
    return output_rows


_STREAM_LEDGER_SCHEMA = "easyicu.stream_batch_ledger/1"


# Resume events that spend the streamed module's retry budget.
_STREAM_RETRY_EVENT_KINDS = frozenset({"isolated_batch_memory_retry", "unverified_kill_retry"})


class StreamBatchFailure(RuntimeError):
    """A streamed module stopped at one batch, with its typed evidence.

    Carries the failure class, the memory evidence (if any), the batch it
    stopped at and the resume events so far, so the module boundary records
    them instead of a string (lead-r13 D3-EXCEPT).
    """

    default_failure_class: Optional[str] = None

    def __init__(
        self,
        message: str,
        failure_class: Optional[str] = None,
        *,
        memory_evidence: Optional[str] = None,
        worker_exit_code: object = None,
        batch_index: Optional[int] = None,
        start_offset: Optional[int] = None,
        batch_size: Optional[int] = None,
        resume_events: Sequence[Mapping] = (),
    ):
        super().__init__(message)
        self.failure_class = failure_class or self.default_failure_class
        self.memory_evidence = memory_evidence
        self.worker_exit_code = worker_exit_code
        self.batch_index = batch_index
        self.start_offset = start_offset
        self.batch_size = batch_size
        self.resume_events = [dict(event) for event in resume_events]

    @property
    def retries_used(self) -> int:
        return sum(1 for e in self.resume_events if e.get("kind") in _STREAM_RETRY_EVENT_KINDS)

    def to_record(self) -> Dict[str, object]:
        return {
            "exception_type": type(self).__name__,
            "failure_class": self.failure_class,
            "memory_evidence": self.memory_evidence,
            "worker_exit_code": self.worker_exit_code,
            "batch_index": self.batch_index,
            "start_offset": self.start_offset,
            "batch_size": self.batch_size,
            "retries_used": self.retries_used,
            "message": str(self),
        }


class StreamBatchMemoryExhausted(StreamBatchFailure):
    """A one-stay streamed batch still ran out of memory."""

    default_failure_class = "out_of_memory"


class StreamBatchWorkerKilled(StreamBatchFailure):
    """An isolated batch worker died without memory evidence."""


class StreamBatchReceiptMissing(StreamBatchFailure):
    """An isolated batch left its part but not one of its receipt sidecars."""

    default_failure_class = "batch_receipt_missing"

    def __init__(self, message: str, *, sidecar_kind: str, **kwargs):
        super().__init__(message, **kwargs)
        self.sidecar_kind = sidecar_kind

    def to_record(self) -> Dict[str, object]:
        return {**super().to_record(), "sidecar_kind": self.sidecar_kind}


def _isolated_batch_retry_history(module: str, events: Sequence[Mapping]) -> List[Dict]:
    """``stream_retry_history`` entries for a module's batch-level retries.

    The stream ledger's ``resume_events`` are the one event source for both
    layers (lead-r13 D3-LEDGER): a batch-level retry (an isolated batch's
    memory retry or unverified-kill retry) is recorded there by the stream
    writer and copied here by the collector. A module-worker retry is
    written into the same ledger by the parent, which already appended its
    own history entry, so it is not repeated.
    """

    entries = []
    for event in events:
        kind = event.get("kind")
        if kind not in _STREAM_RETRY_EVENT_KINDS or event.get("level") == "module_worker":
            continue
        entry = {
            "modules": [module],
            "level": "isolated_batch",
            "event_source": "stream_ledger.resume_events",
            "policy": kind,
            "worker_exit_code": event.get("worker_exit_code"),
            "batch_index": event.get("batch_index"),
            "start_offset": event.get("start_offset"),
            "previous_batch_size": event.get("previous_batch_size"),
            "retry_batch_size": event.get("batch_size"),
            "memory_evidence": event.get("evidence"),
        }
        for key in ("oom_kill_counter", "process_tree_peak_rss_mb", "host_total_memory_mb"):
            if key in event:
                entry[key] = event[key]
        entries.append(entry)
    return entries


def _stream_ids_digest(id_col: str, ids) -> str:
    import hashlib

    digest = hashlib.sha256(str(id_col).encode("utf-8"))
    for value in sorted((repr(v) for v in ids)):
        digest.update(b"\0")
        digest.update(value.encode("utf-8"))
    return digest.hexdigest()


def _write_json_atomic(path, payload) -> None:
    import json
    from pathlib import Path

    target = Path(path)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(temporary, target)


# Load parameters that change how a run executes, never what it computes:
# the batch size and worker count may differ between an attempt and its
# resume (the patient set is bound by ``ids_sha256``).
_STREAM_EXECUTION_PARAMS = frozenset({"batch_size", "patient_ids", "concept_workers", "verbose"})


def _canonical_sha256(payload) -> str:
    import hashlib
    import json

    text = json.dumps(payload, sort_keys=True, default=repr, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stream_load_params_sha256(load_kwargs: Mapping) -> str:
    """The value-affecting load parameters (all but the execution ones)."""

    return _canonical_sha256({
        str(k): v for k, v in load_kwargs.items() if k not in _STREAM_EXECUTION_PARAMS
    })


def _extraction_output_paths(output_dir=None) -> tuple:
    """Run-owned destinations, from output configuration and active log handlers."""
    from ..storage_layout import SCAN_FALLBACK_LOG_ENV

    paths = [output_dir] if output_dir is not None else []
    fallback_log = os.environ.get(SCAN_FALLBACK_LOG_ENV)
    if fallback_log:
        paths.append(fallback_log)
    current = logger
    while current is not None:
        paths.extend(
            handler.baseFilename for handler in current.handlers
            if isinstance(handler, logging.FileHandler)
        )
        current = current.parent if current.propagate else None
    return tuple(paths)


def _stream_source_identity_sha256(data_path, *, excluded_paths=()) -> str:
    """The installation a streamed module reads: its path and file signature.

    Every file under ``data_path`` (its ``conversion_manifest.json``
    included; symlinked directories followed once) contributes its relative
    path, size and modification time. A source replaced, rebuilt or edited
    between an attempt and its resume changes the identity.
    """

    if not data_path:
        return _canonical_sha256({"data_path": None})
    excluded = tuple(os.path.realpath(path) for path in excluded_paths)

    def is_output(path):
        real = os.path.realpath(path)
        return any(os.path.commonpath((real, root)) == root for root in excluded)

    root = os.path.abspath(str(data_path))
    if not os.path.isdir(root):
        try:
            stat = os.stat(root)
            return _canonical_sha256({"data_path": root, "file": [stat.st_size, stat.st_mtime_ns]})
        except OSError as exc:
            return _canonical_sha256({"data_path": root, "unreadable": type(exc).__name__})
    rows = []
    seen = set()
    for directory, subdirs, files in os.walk(root, followlinks=True):
        real = os.path.realpath(directory)
        if real in seen:
            subdirs[:] = []
            continue
        seen.add(real)
        subdirs[:] = sorted(
            name for name in subdirs if not is_output(os.path.join(directory, name))
        )
        relative = os.path.relpath(directory, root)
        for name in sorted(files):
            if is_output(os.path.join(directory, name)):
                continue
            try:
                stat = os.stat(os.path.join(directory, name))
            except OSError as exc:
                rows.append([relative, name, type(exc).__name__])
                continue
            rows.append([relative, name, stat.st_size, stat.st_mtime_ns])
    return _canonical_sha256({"data_path": root, "files": rows})


@lru_cache(maxsize=8)
def _stream_code_identity_sha256(database: str) -> str:
    """The code and dictionaries a run computes with, from the provenance owner.

    Fixed for a process (imported code does not change under it); a resume
    in a new worker recomputes it.
    """

    provenance = _native_export_runtime_provenance(source_name=database or None)
    excluded = {"python_executable", "platform"}
    return _canonical_sha256({k: v for k, v in provenance.items() if k not in excluded})


def _stream_ledger_identity(
    module_name, concepts, load_kwargs, id_col, ids_digest, *, output_paths=(),
) -> dict:
    """What a stream ledger must match to be resumed (lead-r13 D3-RESUME-IDENTITY).

    The module, concepts, database and cohort, plus the source installation,
    the code and dictionary digests and every value-affecting load parameter.
    Only the execution parameters (batch size, workers) may differ.
    """

    from ..storage_seal_publication import assert_roots_published

    database = str(load_kwargs.get("database") or "")
    if load_kwargs.get("data_path") is not None:
        from ..datasource import storage_source

        closure_sha256 = storage_source(
            database, load_kwargs["data_path"], publication_excluded_paths=output_paths,
        ).seal_publication_closure["sha256"]
    else:
        closure_sha256 = assert_roots_published([]).sha256
    return {
        "schema": _STREAM_LEDGER_SCHEMA,
        "module": str(module_name),
        "concepts": list(concepts),
        "database": database,
        "id_col": str(id_col),
        "ids_sha256": ids_digest,
        "seal_publication_closure_sha256": closure_sha256,
        "load_params_sha256": _stream_load_params_sha256(load_kwargs),
        "source_identity_sha256": _stream_source_identity_sha256(
            load_kwargs.get("data_path"), excluded_paths=output_paths,
        ),
        "code_identity_sha256": _stream_code_identity_sha256(database),
    }


def _discard_stream_attempt(ledger: Mapping, destination: Path, *paths: Path) -> int:
    """Remove an earlier attempt's committed parts and files; count its batches."""

    batches = [b for b in (ledger.get("batches") or []) if isinstance(b, Mapping)]
    for entry in batches:
        if entry.get("part"):
            destination.with_name(str(entry["part"])).unlink(missing_ok=True)
    for path in paths:
        path.unlink(missing_ok=True)
    return len(batches)


def _stream_module_batches_to_parquet(
    module_name: str,
    concepts: List[str],
    load_kwargs: Dict,
    patient_ids_filter: Dict,
    batch_size: int,
    output_dir: str,
    *,
    loader=None,
    adaptive_batch_growth: bool = False,
    replay_boundaries: Optional[Sequence[int]] = None,
    typed_absence_reasons: Optional[Dict[str, str]] = None,
    batch_workers: int = 1,
    batch_worker_limits: Optional[Dict] = None,
) -> Optional[Dict]:
    """Write bounded patient batches as committed parts, then one module file.

    This is the constrained-host export path: no full module DataFrame and no
    final ``concat`` are materialised in the worker.

    Resumable (lead-r13 #13): every batch is committed as its own part file
    and recorded in a ledger (``.<module>.stream_ledger.json``) with the
    patient order fixed when the run was planned. A run that finds a ledger
    of the same module, concepts, database and cohort continues after its
    last committed batch at the given ``batch_size``; it never restarts from
    batch 1. The module file is assembled from the parts in batch order only
    after every batch is committed: an isolated batch part is appended in
    64k-row record batches, an in-process part as one table (the layouts the
    writer used before), so the bytes depend only on the batch boundaries.
    The boundaries are recorded in ``stream_batches`` (``start_offset`` and
    ``stays``); ``replay_boundaries`` re-runs them exactly.

    An isolated batch whose child ran out of memory (evidence, see
    ``_worker_memory_evidence``) is retried from the same offset at half the
    size, down to one stay.

    When supplied, ``typed_absence_reasons`` receives the codes agreed upon by
    every committed batch, including when there are no parts to assemble.
    """
    import json
    import multiprocessing as mp
    import uuid
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq
    from easyicu import load_concepts as _lc

    if not patient_ids_filter or len(patient_ids_filter) != 1:
        raise ValueError("streamed module export requires one patient-id filter")
    id_col, cohort_ids = next(iter(patient_ids_filter.items()))
    if batch_size < 1:
        raise ValueError("streamed module export batch_size must be positive")
    cohort_ids = list(cohort_ids)

    destination = Path(output_dir) / f"{module_name}.parquet"
    partial = destination.with_name(f".{module_name}.partial.parquet")
    ledger_path = destination.with_name(f".{module_name}.stream_ledger.json")
    order_path = destination.with_name(f".{module_name}.stream_order.parquet")
    identity = _stream_ledger_identity(
        module_name, concepts, load_kwargs, id_col,
        _stream_ids_digest(id_col, cohort_ids),
        output_paths=_extraction_output_paths(output_dir),
    )

    resume_events: list = []
    ledger = None
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if not isinstance(ledger, dict):
            raise ValueError(f"{module_name}: stream ledger is not a ledger ({ledger_path.name})")
        closure_key = "seal_publication_closure_sha256"
        if ledger.get(closure_key) != identity[closure_key]:
            from ..storage_seal_publication import SealPublicationError, UNACCEPTED

            raise SealPublicationError(
                UNACCEPTED, Path(load_kwargs.get("data_path") or "."),
                "resume publication closure differs or was not recorded at start",
            )
        changed = sorted(k for k in identity if ledger.get(k) != identity[k])
        if changed:
            # A different source, code, dictionary, load parameter or request:
            # the committed batches are not this run's, so it starts fresh and
            # says why (D3-RESUME-IDENTITY).
            discarded = _discard_stream_attempt(
                ledger, destination, ledger_path, order_path, partial
            )
            resume_events.append({
                "kind": "resume_refused_identity_changed",
                "changed": changed,
                "discarded_batches": discarded,
            })
            ledger = None
    if ledger is not None:
        all_ids = pq.read_table(order_path).column("id").to_pylist()
        if _stream_ids_digest(id_col, all_ids) != identity["ids_sha256"]:
            raise ValueError(f"{module_name}: stream order file does not match its ledger")
        # An assembly interrupted by the kill is redone from the parts.
        partial.unlink(missing_ok=True)
        batch_telemetry = list(ledger["batches"])
        resume_events = list(ledger.get("resume_events") or [])
        start = sum(int(b["stays"]) for b in batch_telemetry)
        resume_events.append({
            "kind": "resume_after_worker_retry",
            "next_batch_index": len(batch_telemetry) + 1,
            "start_offset": start,
            "previous_batch_size": ledger.get("current_batch_size"),
            "batch_size": int(batch_size),
            "reason": ledger.get("pending_reason"),
        })
        planned_partition_count = ledger["initial_planned_partition_count"]
        patient_partition_strategy = ledger["patient_partition_strategy"]
        initial_batch_size = ledger["initial_batch_size"]
    else:
        if partial.exists() or partial.is_symlink():
            raise ValueError(f"refusing stale streamed module partial: {partial}")
        all_ids, planned_partition_count, patient_partition_strategy = (
            _order_stream_patient_ids(
                cohort_ids, int(batch_size), str(load_kwargs.get("database") or "")
            )
        )
        batch_telemetry = []
        start = 0
        initial_batch_size = int(batch_size)
        pq.write_table(pa.table({"id": pa.array(all_ids)}), order_path)
        ledger = {
            **identity,
            "initial_batch_size": initial_batch_size,
            "initial_planned_partition_count": planned_partition_count,
            "patient_partition_strategy": patient_partition_strategy,
            "batches": [],
            "resume_events": [],
        }

    def commit_ledger(current, pending_reason=None):
        ledger.update({
            "batches": batch_telemetry,
            "resume_events": resume_events,
            "current_batch_size": int(current),
            "pending_reason": pending_reason,
        })
        _write_json_atomic(ledger_path, ledger)

    current_batch_size = int(batch_size)
    commit_ledger(current_batch_size)
    batch_load_kwargs = dict(load_kwargs)
    batch_load_kwargs.pop("patient_ids", None)
    isolate_batch_process = _requires_isolated_stream_batch(
        str(load_kwargs.get("database") or ""),
        module_name,
    )
    defer_merge = isolate_batch_process and (
        _normalise_stream_database(str(load_kwargs.get("database") or "")),
        module_name,
    ) in _DEFERRED_STREAM_MERGE_TARGETS
    if batch_workers > 1:
        # Assembly uses its own working set after the batch pool has drained.
        defer_merge = True
    batch_process_context = _get_extraction_mp_context(mp) if isolate_batch_process else None
    stay_binding = None
    if isolate_batch_process and load_kwargs.get("data_path"):
        from ..storage_binding import child_binding
        from ..datasource import storage_source

        stay_binding = child_binding(storage_source(
            str(load_kwargs.get("database") or ""), str(load_kwargs["data_path"]),
        ))
    writer = None
    keep_parts = False
    # The module schema: the first batch's (a resumed run reads it back from
    # the first committed part).
    first_part = batch_telemetry_first_part(batch_telemetry)
    schema = pq.read_schema(destination.with_name(first_part)) if first_part else None
    produced_concepts: set = set()
    appended_parts = 0
    pending = {}

    def launch_batch(index, offset, ids, slot=None):
        part = destination.with_name(f".{module_name}.batch-{index:05d}.parquet")
        marker = part.with_name(f".{part.name}.failure.json")
        for target in (part, marker):
            target.unlink(missing_ok=True)
        kills_before = _cgroup_oom_kills()
        process = batch_process_context.Process(
            target=_write_isolated_stream_batch,
            args=(
                module_name, concepts, {**batch_load_kwargs, "batch_size": len(ids)},
                {id_col: ids}, _frozen_resolver_pool_config(), stay_binding, str(part),
            ),
            daemon=False,
        )
        attempt = {"module": module_name, "batch_index": index,
                   "start_offset": offset, "attempt_id": uuid.uuid4().hex}
        # The spawn main writes its origin before the target runs.
        startup = {"cpu_slot": slot} if slot is not None else {}
        _start_extraction_worker(process, batch_worker_limits, stream_attempt=json.dumps(attempt), **startup)
        return process, slot, attempt, kills_before

    def cancel_pending():
        for process, _, attempt, _ in pending.values():
            if process.exitcode is None:
                process.kill()
            process.join()
            process.close()
            index = attempt["batch_index"]
            part = destination.with_name(f".{module_name}.batch-{index:05d}.parquet")
            for target in (
                part, part.with_name(f".{part.name}.partial"),
                part.with_name(f".{part.name}.failure.json"),
                _stream_batch_bounds_sidecar(part), _stream_batch_fill_sidecar(part),
            ):
                target.unlink(missing_ok=True)
        pending.clear()

    def fill_batch_slots(index, offset):
        # A completed later batch releases its CPU slot immediately. Bound
        # the lookahead even when the first partition takes unusually long.
        active_slots = {job[1] for job in pending.values() if job[0].exitcode is None}
        free_slots = sorted(set(range(batch_workers)) - active_slots)
        lookahead = 2 * batch_workers - len(pending)
        next_offset = offset + len(pending) * current_batch_size
        next_index = index + len(pending)
        for slot in free_slots[:lookahead]:
            ids = all_ids[next_offset : next_offset + current_batch_size]
            if not ids:
                break
            pending[next_offset] = launch_batch(next_index, next_offset, ids, slot)
            next_offset += len(ids)
            next_index += 1

    def append_committed_parts(current_table=None) -> None:
        """Append committed parts not yet in the output, in batch order.

        A part file stays on disk until the module is published, so a retry
        can resume from it; the output writer is rebuilt from the parts.
        ``current_table`` is the in-memory table of the newest in-process
        part, written directly instead of being read back.
        """
        nonlocal writer, appended_parts
        parts_now = [b for b in batch_telemetry if b.get("part")]
        for position in range(appended_parts, len(parts_now)):
            entry = parts_now[position]
            part_file = destination.with_name(entry["part"])
            part_schema = pq.read_schema(part_file)
            # Produced = returned by the loader in some batch, as for a
            # whole-module load; Arrow's structural nulls in a part schema
            # are not production (a ledger from before the receipt falls
            # back to the part schema).
            if "loader_concepts" in entry:
                produced_concepts.update(entry["loader_concepts"])
            else:
                produced_concepts.update(c for c in concepts if c in part_schema.names)
            if writer is None:
                writer = pq.ParquetWriter(partial, schema, compression="snappy")
            if entry["batch_process_isolation"]:
                appended_rows = _append_isolated_stream_batch(
                    part_file,
                    writer=writer,
                    schema=schema,
                    pyarrow_module=pa,
                    parquet_module=pq,
                )
            elif current_table is not None and position == len(parts_now) - 1:
                writer.write_table(current_table)
                appended_rows = current_table.num_rows
            else:
                part_table = pq.read_table(part_file)
                writer.write_table(part_table)
                appended_rows = part_table.num_rows
                del part_table
            if appended_rows != int(entry["output_rows"]):
                raise RuntimeError(
                    f"{module_name}: batch row count changed during assembly: "
                    f"{part_file.name}"
                )
            appended_parts = position + 1
            _release_stream_batch_memory(pa)

    try:
        while start < len(all_ids):
            table = None
            batch = None
            index = len(batch_telemetry) + 1
            if replay_boundaries is not None:
                current_batch_size = int(replay_boundaries[index - 1])
            batch_ids = all_ids[start : start + current_batch_size]
            # Keep the inner ``load_concepts`` boundary identical to the outer
            # writer boundary.
            batch_load_kwargs["batch_size"] = len(batch_ids)
            batch_absence_sink = None
            if typed_absence_reasons is not None:
                batch_absence_sink = TypedAbsenceSink()
                batch_load_kwargs["_typed_absence_sink"] = batch_absence_sink
            batch_sampler = _RSSPeakSampler().start()
            frame = None
            output_rows = 0
            part_name = None
            batch_bounds: Dict = {}
            worker_attempt = {}
            batch_part = destination.with_name(f".{module_name}.batch-{index:05d}.parquet")
            if not isolate_batch_process and (batch_part.exists() or batch_part.is_symlink()):
                # An uncommitted part of a killed attempt (the ledger did not
                # record it): it is redone.
                batch_part.unlink()
            try:
                if isolate_batch_process:
                    marker = batch_part.with_name(f".{batch_part.name}.failure.json")
                    if batch_workers > 1:
                        from multiprocessing.connection import wait

                        fill_batch_slots(index, start)
                        process, _, attempt, kills_before = pending[start]
                        while process.exitcode is None:
                            sentinels = [job[0].sentinel for job in pending.values() if job[0].exitcode is None]
                            if sentinels:
                                wait(sentinels)
                                fill_batch_slots(index, start)
                    else:
                        process, _, attempt, kills_before = launch_batch(index, start, batch_ids)
                    process.join()
                    worker_attempt = {"stream_attempt": attempt,
                                      "worker_pid": getattr(process, "pid", None),
                                      "worker_exit_code": process.exitcode}
                    exitcode = process.exitcode
                    if batch_workers > 1:
                        process.close()
                        del pending[start]
                    if exitcode != 0:
                        cancel_pending()
                        batch_workers = 1
                        batch_worker_limits = None
                        record = (
                            json.loads(marker.read_text(encoding="utf-8"))
                            if marker.exists() else None
                        )
                        marker.unlink(missing_ok=True)
                        batch_part.unlink(missing_ok=True)
                        batch_part.with_name(f".{batch_part.name}.partial").unlink(missing_ok=True)
                        delta = _oom_kill_delta(kills_before, _cgroup_oom_kills())
                        evidence = _worker_memory_evidence(
                            exitcode, [record] if record else [], delta
                        )
                        if evidence and current_batch_size > 1:
                            retry = _next_oom_retry_batch_size(current_batch_size)
                            resume_events.append({
                                "kind": "isolated_batch_memory_retry",
                                "batch_index": index,
                                "start_offset": start,
                                "previous_batch_size": current_batch_size,
                                "batch_size": retry,
                                "evidence": evidence,
                                **worker_attempt,
                                "part_discarded": True,
                                "discarded_part": batch_part.name,
                                "termination_evidence": {
                                    "oom_kill_delta": delta,
                                    "failures": [{k: record[k] for k in (
                                        "memory_exhausted", "exception_type") if k in record}]
                                    if record else [],
                                },
                            })
                            current_batch_size = retry
                            commit_ledger(current_batch_size)
                            continue
                        if (
                            not evidence
                            and current_batch_size > 1
                            and not any(
                                event.get("kind") == "unverified_kill_retry"
                                for event in resume_events
                            )
                            and _unverified_kill_retry_eligible(
                                exitcode, [record] if record else [], delta
                            )
                        ):
                            retry = _next_oom_retry_batch_size(current_batch_size)
                            resume_events.append({
                                "kind": "unverified_kill_retry",
                                "level": "isolated_batch",
                                "batch_index": index,
                                "start_offset": start,
                                "previous_batch_size": current_batch_size,
                                "batch_size": retry,
                                "oom_kill_counter": "unavailable",
                                **worker_attempt,
                                "part_discarded": True,
                                "discarded_part": batch_part.name,
                                # Supporting evidence only: the sampled peak of
                                # this process tree while the child ran.
                                "process_tree_peak_rss_mb": round(
                                    batch_sampler.peak_rss_mb, 1
                                ),
                                "host_total_memory_mb": _host_total_memory_mb(),
                            })
                            current_batch_size = retry
                            commit_ledger(current_batch_size)
                            continue
                        failure_class = _worker_failure_class(
                            exitcode, [record] if record else [], delta
                        )
                        message = (
                            f"{module_name}: isolated batch worker exited "
                            f"with code {exitcode} ({failure_class})"
                        )
                        failure = dict(
                            memory_evidence=evidence,
                            worker_exit_code=exitcode,
                            batch_index=index,
                            start_offset=start,
                            batch_size=current_batch_size,
                            resume_events=resume_events,
                        )
                        if evidence:
                            raise StreamBatchMemoryExhausted(message, **failure)
                        raise StreamBatchWorkerKilled(message, failure_class, **failure)
                    bounds_sidecar = _stream_batch_bounds_sidecar(batch_part)
                    if not bounds_sidecar.is_file():
                        # Typed, and outside the bounds-accounting wrapper: a
                        # missing receipt is a batch failure, not an audit error.
                        raise StreamBatchReceiptMissing(
                            f"isolated batch {index} left no bounds counts",
                            sidecar_kind="bounds",
                            batch_index=index,
                            start_offset=start,
                            batch_size=len(batch_ids),
                            resume_events=resume_events,
                        )
                    with source_bounds_accounting(f"isolated_batch_hand_back[{module_name}:{index}]"):
                        batch_bounds = json.loads(bounds_sidecar.read_text(encoding="utf-8"))
                        bounds_sidecar.unlink()
                    fill_sidecar = _stream_batch_fill_sidecar(batch_part)
                    if not fill_sidecar.is_file():
                        raise StreamBatchReceiptMissing(
                            f"isolated batch {index} left no batch receipt",
                            sidecar_kind="batch_receipt",
                            batch_index=index,
                            start_offset=start,
                            batch_size=len(batch_ids),
                            resume_events=resume_events,
                        )
                    batch_receipt = json.loads(fill_sidecar.read_text(encoding="utf-8"))
                    fill_sidecar.unlink()
                    batch_fills = list(batch_receipt["merge_empty_index_filled"])
                    batch_loader_concepts = list(batch_receipt["loader_concepts"])
                    batch_absence = batch_receipt.get("typed_absence_reasons", {})
                    if batch_part.exists():
                        part_name = batch_part.name
                        output_rows = int(pq.ParquetFile(batch_part).metadata.num_rows)
                        if schema is None:
                            schema = pq.read_schema(batch_part)
                else:
                    with bounds_scope() as bounds_records, merge_fill_scope() as batch_fills:
                        batch = _load_stream_module_batch(
                            _lc,
                            module_name=module_name,
                            concepts=concepts,
                            load_kwargs=batch_load_kwargs,
                            patient_ids={id_col: batch_ids},
                            loader=loader,
                            pyarrow_module=pa,
                        )
                    with source_bounds_accounting(f"stream_batch_commit[{module_name}:{index}]"):
                        batch_bounds = bounds_totals(bounds_records)
                    batch_absence = batch_absence_sink.codes() if batch_absence_sink is not None else {}
                    frame, export_counts = _normalise_counted(batch, concepts, reorder=False)
                    if frame is None and module_name in THESIS_SUPPORT_MODULES:
                        frame = batch
                    with source_bounds_accounting(f"stream_batch_commit[{module_name}:{index}]"):
                        batch_bounds = merge_bounds_drops(batch_bounds, export_counts)
                    batch_loader_concepts = (
                        [c for c in concepts if c in frame.columns] if frame is not None else []
                    )
                    if frame is not None:
                        if id_col in frame.columns:
                            outside_batch = frame[id_col].notna() & ~frame[id_col].isin(
                                batch_ids
                            )
                            if bool(outside_batch.any()):
                                outside_count = int(
                                    frame.loc[outside_batch, id_col].nunique()
                                )
                                raise ValueError(
                                    f"{module_name}: streamed batch returned "
                                    f"{outside_count} {id_col} values outside the "
                                    "requested patient partition"
                                )
                        table = _module_arrow_table(
                            frame,
                            concepts,
                            pa,
                            module=module_name,
                            schema=schema,
                        )
                        if schema is None:
                            schema = table.schema
                        temporary = batch_part.with_name(f".{batch_part.name}.tmp")
                        pq.write_table(table, temporary, compression="snappy")
                        os.replace(temporary, batch_part)
                        part_name = batch_part.name
                        output_rows = len(frame)
            finally:
                batch_memory = batch_sampler.stop()

            batch_telemetry.append(
                {
                    "batch_index": index,
                    "start_offset": start,
                    "stays": len(batch_ids),
                    "inner_load_batch_size": int(batch_load_kwargs["batch_size"]),
                    "output_rows": output_rows,
                    "batch_process_isolation": isolate_batch_process,
                    "part": part_name,
                    # Committed with the batch: a resumed run sums these.
                    "source_bounds": batch_bounds,
                    # Concepts whose empty slice took this batch's time index.
                    "merge_empty_index_filled": sorted(set(batch_fills)),
                    # Concepts the loader returned for this batch; Arrow's
                    # structural nulls do not make a concept produced.
                    "loader_concepts": batch_loader_concepts,
                    **({"typed_absence_reasons": batch_absence} if batch_absence else {}),
                    **worker_attempt,
                    **batch_memory,
                }
            )
            commit_ledger(current_batch_size)
            if not defer_merge:
                # Established schedule: append after each batch (a deferred
                # target merges once every batch is committed).
                append_committed_parts(table)
            del table
            del batch, frame
            _clear_stream_loader_caches(loader)
            _release_stream_batch_memory(pa)
            start += len(batch_ids)
            if (
                adaptive_batch_growth
                and replay_boundaries is None
                and len(batch_telemetry) == 1
                and start < len(all_ids)
            ):
                current_batch_size = _adapt_stream_batch_size_from_first_batch(
                    current_batch_size,
                    observed_working_set_mb=batch_memory["peak_working_set_mb"],
                    available_memory_mb=batch_memory["available_memory_mb_at_start"],
                    remaining_patients=len(all_ids) - start,
                )
                commit_ledger(current_batch_size)

        parts = [b for b in batch_telemetry if b.get("part")]
        rows = sum(int(b["output_rows"]) for b in batch_telemetry)
        append_committed_parts()
        if writer is not None:
            writer.close()
            writer = None
            os.replace(partial, destination)
        for entry in parts:
            destination.with_name(entry["part"]).unlink(missing_ok=True)
        ledger_path.unlink(missing_ok=True)
        order_path.unlink(missing_ok=True)
        if typed_absence_reasons is not None and batch_telemetry:
            first, *remaining = [
                batch.get("typed_absence_reasons", {}) for batch in batch_telemetry
            ]
            typed_absence_reasons.update({
                concept: reason
                for concept, reason in first.items()
                if all(codes.get(concept) == reason for codes in remaining)
            })
        if not parts:
            return None
    except BaseException as exc:
        cancel_pending()
        if writer is not None:
            writer.close()
        partial.unlink(missing_ok=True)
        if _is_memory_exception(exc):
            # Committed parts and the ledger stay for the retry, which
            # continues after the last committed batch.
            keep_parts = True
            commit_ledger(current_batch_size, pending_reason="memory_exception")
        elif isinstance(exc, StreamBatchFailure):
            # A terminated module keeps its failure ledger (D3-EXCEPT): the
            # committed parts, the resume events and why it stopped.
            keep_parts = True
            ledger["termination"] = exc.to_record()
            commit_ledger(current_batch_size, pending_reason=exc.failure_class)
        if not keep_parts:
            for entry in batch_telemetry:
                if entry.get("part"):
                    destination.with_name(entry["part"]).unlink(missing_ok=True)
            ledger_path.unlink(missing_ok=True)
            order_path.unlink(missing_ok=True)
        raise

    return {
        "path": str(destination),
        "rows": rows,
        "concepts": [name for name in concepts if name in produced_concepts],
        "stream_batches": [
            {
                k: v for k, v in b.items()
                if k not in ("part", "source_bounds", "typed_absence_reasons")
            }
            for b in batch_telemetry
        ],
        "source_bounds": merge_bounds_drops(
            *(b.get("source_bounds") for b in batch_telemetry)
        ),
        "stream_resume_events": resume_events,
        "initial_batch_size": int(initial_batch_size),
        "final_planned_batch_size": current_batch_size,
        "adaptive_batch_growth": bool(adaptive_batch_growth),
        "patient_partition_strategy": patient_partition_strategy,
        "batch_process_isolation": isolate_batch_process,
        "deferred_batch_merge": defer_merge,
        "initial_planned_partition_count": planned_partition_count,
    }


def batch_telemetry_first_part(batch_telemetry) -> Optional[str]:
    """The first committed part (its schema is the module's), if any."""

    for entry in batch_telemetry:
        if entry.get("part"):
            return entry["part"]
    return None


def _tags_storage_module(module_name_of):
    """Run a module load with its storage module tag set, and restored after.

    Availability records made while the module loads (in this process, or
    in an isolated child started meanwhile) name the module (delta17w).
    """
    import functools

    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            from ..storage_layout import storage_module

            with storage_module(module_name_of(args, kwargs)):
                return function(*args, **kwargs)

        return wrapper

    return decorate


@_tags_storage_module(lambda args, kwargs: kwargs.get("module_name", args[0] if args else None))
def _run_module_extraction(
    module_name: str,
    concepts: List[str],
    database: str,
    data_path: str,
    patient_ids_filter: Optional[Dict],
    batch_size: Optional[int],
    output_dir: str,
    use_sofa2: bool = False,
    loader=None,
    stream_output_batches: bool = False,
    adaptive_stream_batches: bool = False,
    batch_workers: int = 1,
    batch_worker_limits: Optional[Dict] = None,
) -> None:
    """加载一个模块的所有概念并写入 parquet + _manifest.json。

    在 worker 子进程内运行；``loader`` 由分组 worker 传入，用于 OOM 降级
    重试前先清掉共享缓存释放内存。
    """
    import json
    import os
    import time
    import traceback
    import pandas as pd
    from easyicu import load_concepts as _lc

    if module_name in NATIVE_EVENT_MODULES:
        from .event_extraction import run_event_extraction

        run_event_extraction(module=module_name, database=database, data_path=data_path,
                             patient_ids=patient_ids_filter, batch_size=batch_size, output_dir=output_dir)
        return

    t0 = time.time()
    module_memory_sampler = _RSSPeakSampler().start()
    saved = {}
    errors = []
    stream_info = None

    # 构造 load_concepts 参数
    # use_sofa2 显式传入：分组模式下保持全组 loader 配置一致，
    # 避免 sofa2 自动检测切换字典时重建 loader、丢掉组内共享缓存。
    warnings = []
    kwargs = dict(
        data_path=data_path,
        database=database,
        concepts=concepts,
        verbose=False,
        merge=True,
        concept_workers=1,
        use_sofa2=use_sofa2,
        _defer_empty_columns_to_arrow=True,
    )
    if patient_ids_filter:
        kwargs["patient_ids"] = patient_ids_filter
    kwargs.update(subhour_load_options(module_name))

    # ── 一个模块一次 load、合并成一个宽表、写一个 {module}.parquet（不重复 io）──
    # load_concepts 一次拿到该模块**所有概念**（chartevents/labevents 等共享源表只扫
    # 一次；内部若按患者分批也由它自己 concat，对外仍是一次调用、一次扫描）。
    #
    # 分批大小已由 ``plan_extraction_resources`` 在主进程中唯一决定。
    # 这里不再调用旧 ``auto_batch_size`` 进行第二次改写；否则同一次
    # release 的预检计划、manifest 和实际执行可能不一致。
    if batch_size:
        kwargs["batch_size"] = batch_size

    streamed = False
    result = None
    memory_exhausted = False
    stream_failure = None
    typed_absence_reasons: Dict[str, str] = {}
    if not stream_output_batches:
        kwargs["_typed_absence_sink"] = TypedAbsenceSink()
    # Bounds counts of a whole-module load (a streamed module commits its
    # own per batch); a retried load starts its counts afresh.
    module_bounds_scope = bounds_scope()
    module_export_counts: dict = {}
    module_bounds_records = module_bounds_scope.__enter__()
    module_fill_scope = merge_fill_scope()
    module_fills = module_fill_scope.__enter__()
    try:
        if stream_output_batches and (
            module_name != FIRST_IN_HOSP_FROZEN or any((patient_ids_filter or {}).values())
        ):
            if not patient_ids_filter or not batch_size:
                raise ValueError(
                    "streamed module export requires patient_ids and batch_size"
                )
            streamed = True
            from ..storage_binding import binding_unit

            # One binding unit across the module's batches (or the run's, when a
            # group worker opened it): every read verifies against one source
            # binding; batch boundaries drop only the stay-table payload.
            with binding_unit():
                stream_info = _stream_module_batches_to_parquet(
                    module_name,
                    concepts,
                    kwargs,
                    patient_ids_filter,
                    int(batch_size),
                    output_dir,
                    loader=loader,
                    adaptive_batch_growth=adaptive_stream_batches,
                    typed_absence_reasons=typed_absence_reasons,
                    **({"batch_workers": batch_workers, "batch_worker_limits": batch_worker_limits}
                       if batch_workers > 1 else {}),
                )
            if stream_info is not None:
                saved[module_name] = stream_info
        else:
            result = _load_module_concepts(_lc, module_name=module_name, load_kwargs=kwargs)
    except MemoryError:
        traceback.print_exc()
        if streamed:
            errors.append(f"streamed module export exhausted memory: {module_name}")
            memory_exhausted = True
            result = {}
        else:
            if loader is not None:
                try:
                    loader.concept_resolver.clear_table_cache()
                except Exception:
                    pass
            _n = 0
            try:
                _n = (
                    len(next(iter(patient_ids_filter.values())))
                    if patient_ids_filter
                    else 0
                )
            except Exception:
                _n = 0
            from easyicu.runtime.memory_manager import (
                MAX_EXTRACT_CHUNKS as _MAX_CH,
                ceil_div as _cdiv,
            )

            fallback_bs = max(10000, _cdiv(_n, _MAX_CH)) if _n else 10000
            errors.append(
                f"{module_name}: one-shot OOM, retrying batched (batch_size={fallback_bs})"
            )
            kwargs["batch_size"] = fallback_bs
            # Only the committed attempt counts: the failed attempt's bounds
            # and merge fills are dropped before the retry.
            module_bounds_records.clear()
            module_fills.clear()
            kwargs["_typed_absence_sink"] = TypedAbsenceSink()
            try:
                result = _load_module_concepts(_lc, module_name=module_name, load_kwargs=kwargs)
            except Exception as e:
                traceback.print_exc()
                errors.append(f"load_concepts({module_name}) batched: {e}")
                result = {}
    except StreamBatchFailure as e:
        # Typed at the module boundary (D3-EXCEPT): the failure class, its
        # memory evidence, the retry budget used and the resume events are
        # recorded, not flattened to text. The batch-level retries are spent
        # (a one-stay batch or a refused kill), so the module is not marked
        # for a smaller retry; it fails, and publication refuses it.
        traceback.print_exc()
        errors.append(f"streamed export({module_name}): {e}")
        stream_failure = e.to_record()
        stream_failure["resume_events"] = list(e.resume_events)
        result = {}
    except Exception as e:
        traceback.print_exc()
        errors.append(
            f"{'streamed export' if streamed else 'load_concepts'}({module_name}): {e}"
        )
        # A DuckDB OutOfMemoryException (by type, through the cause chain)
        # is retried like a memory-killed worker; message text is not read.
        memory_exhausted = _is_memory_exception(e)
        result = {}
    finally:
        module_bounds_scope.__exit__(None, None, None)
        module_fill_scope.__exit__(None, None, None)

    # 写出：load_concepts(merge=True) 直接返回该模块宽表（id + time + 每概念一列），
    # 与 web 端(dataio.py)完全一致的成熟路径。**不再自造合并**——避免 endtime 列冲突、
    # 递归概念(oxygenation_index/adv_resp/ecmo…)一次性 load 爆内存、以及把含 numpy 的
    # 逐概念元数据塞进 manifest 导致 json.dump 崩溃等"手写合并"问题。生理边界在
    # load_concepts 内部按 filter_bounds 预聚合强制（与 web 端同一套）。
    if streamed:
        pass
    elif isinstance(result, pd.DataFrame) and (len(result) > 0 or module_name in THESIS_SUPPORT_MODULES):
        try:
            if not result.empty:
                result, module_export_counts = _normalise_counted(result, concepts, reorder=False)
            _cols = [c for c in concepts if c in result.columns]
            path = os.path.join(output_dir, f"{module_name}.parquet")
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = _module_arrow_table(
                result,
                concepts,
                pa,
                module=module_name,
            )
            pq.write_table(table, path, compression="snappy")
            saved[module_name] = {
                "path": path,
                "rows": len(result),
                "concepts": _cols,
            }
        except Exception as e:
            traceback.print_exc()
            errors.append(f"write({module_name}): {e}")
    elif isinstance(result, dict) and result:
        # merge=True 应始终返回 DataFrame；若意外返回 dict，大声记错而不静默丢数据。
        errors.append(
            f"{module_name}: merge=True returned a dict ({len(result)} concepts) unexpectedly; not written"
        )

    elapsed = time.time() - t0
    memory_stats = module_memory_sampler.stop()
    from ..storage_layout import module_unavailability

    if "_typed_absence_sink" in kwargs:
        typed_absence_reasons = kwargs["_typed_absence_sink"].codes()

    manifest = {
        "module": module_name,
        "saved": saved,
        "errors": errors,
        "warnings": warnings,
        "memory_exhausted": bool(memory_exhausted),
        "elapsed_sec": round(elapsed, 1),
        # Declared tables with no physical source, read as empty (delta17w).
        "storage_unavailable": module_unavailability(module_name),
        **memory_stats,
    }
    if typed_absence_reasons and not errors:
        manifest["typed_absence_reasons"] = typed_absence_reasons
    # (batch, concept) pairs whose empty slice took the batch index; a
    # whole-module load has no batch id (r13mergeidx).
    manifest["merge_empty_index_filled"] = (
        [
            {"batch_id": entry.get("batch_index"), "concept": concept}
            for entry in stream_info.get("stream_batches", [])
            for concept in entry.get("merge_empty_index_filled", [])
        ]
        if stream_info is not None
        else [{"batch_id": None, "concept": c} for c in sorted(set(module_fills))]
    )
    manifest["source_bounds"] = (
        dict(stream_info.get("source_bounds") or {})
        if stream_info is not None
        else ({} if errors else merge_bounds_drops(
            bounds_totals(module_bounds_records), module_export_counts
        ))
    )
    if stream_info is not None:
        manifest["stream_batches"] = stream_info.get("stream_batches", [])
        manifest["initial_batch_size"] = stream_info.get("initial_batch_size")
        manifest["final_planned_batch_size"] = stream_info.get(
            "final_planned_batch_size"
        )
        manifest["adaptive_batch_growth"] = stream_info.get(
            "adaptive_batch_growth",
            False,
        )
        manifest["patient_partition_strategy"] = stream_info.get(
            "patient_partition_strategy"
        )
        manifest["initial_planned_partition_count"] = stream_info.get(
            "initial_planned_partition_count"
        )
        manifest["batch_process_isolation"] = stream_info.get(
            "batch_process_isolation",
            False,
        )
        manifest["deferred_batch_merge"] = stream_info.get("deferred_batch_merge", False)
        manifest["stream_resume_events"] = stream_info.get("stream_resume_events", [])
    if stream_failure is not None:
        manifest["stream_failure"] = {
            k: v for k, v in stream_failure.items() if k != "resume_events"
        }
        manifest["stream_resume_events"] = stream_failure["resume_events"]
    with open(os.path.join(output_dir, "_manifest.json"), "w") as f:
        json.dump(manifest, f)


def _extract_module_worker(
    concepts: List[str],
    database: str,
    data_path: str,
    patient_ids_filter: Optional[Dict] = None,
    batch_size: Optional[int] = None,
    output_dir: str = "",
    module_name: str = "",
):
    """（兼容包装）单模块子进程入口。

    新的默认入口是 _extract_module_group_worker（组内共享源表扫描）；
    保留此包装以兼容仍按单模块 spawn 的旧调用方。
    """
    _extract_worker_env_setup(data_path)
    _run_module_extraction(
        module_name,
        concepts,
        database,
        data_path,
        patient_ids_filter,
        batch_size,
        output_dir,
    )


def _require_timed_positive_suspicion(
    frame,
    *,
    id_col: str,
    time_col: str,
    database: str,
) -> None:
    """Fail closed when a positive suspected-infection event has no time.

    Sepsis-3 applies a SOFA-delta window around the suspected-infection event,
    so a positive ``susp_inf`` value is not meaningful without an event time.
    Native-v2 always materialises a ``charttime`` field, including as an
    all-null structural column; checking column presence alone is therefore
    insufficient.  This validation is deliberately scoped to ``susp_inf`` and
    does not reject stay-level support fields such as ``infection_icd``.
    """
    if "susp_inf" not in frame.columns:
        raise ValueError("Sepsis dependency lacks susp_inf")

    positive = frame["susp_inf"].eq(True).fillna(False)
    if not bool(positive.any()):
        return
    if time_col not in frame.columns:
        raise ValueError(
            f"{database} Sepsis dependency has positive susp_inf rows but lacks "
            f"the required time column '{time_col}'"
        )

    missing_time = positive & frame[time_col].isna()
    if not bool(missing_time.any()):
        return
    sample_ids = (
        frame.loc[missing_time, id_col].drop_duplicates().head(5).tolist()
        if id_col in frame.columns
        else []
    )
    raise ValueError(
        f"{database} Sepsis dependency has {int(missing_time.sum())} positive "
        f"susp_inf rows with null {time_col}; sample {id_col}={sample_ids}. "
        "A timed Sepsis-3 window cannot be derived from stay-level positives."
    )


def _consolidate_special_score_dependency(
    frame,
    *,
    score_name: str,
    id_col: str,
    time_col: str,
    database: str = "",
):
    """Build one score per stay/time before applying a Sepsis delta window.

    Streamed score artifacts are producer outputs, not yet native-v2 files.
    Multiple component rows may therefore share a key. A Sepsis delta over
    those arbitrary within-key row orders can create a false same-time rise;
    collapse component severity first and derive the total second.
    """

    import pandas as pd

    if score_name == "sofa":
        components = list(_SOFA1_COMPONENT_NAMES)
        required = {id_col, time_col, *components}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"SOFA-1 Sepsis dependency lacks columns: {sorted(missing)}"
            )
        grouped = (
            frame[[id_col, time_col, *components]]
            .groupby([id_col, time_col], as_index=False, sort=False, dropna=False)
            .max()
        )
        grouped[score_name] = grouped[components].sum(axis=1, skipna=True)
        return grouped[[id_col, time_col, score_name]]

    if score_name != "sofa2":
        raise ValueError(f"Unsupported Sepsis score dependency: {score_name}")
    components = list(SOFA2_COMPONENT_NAMES)
    available = [f"{component}_available" for component in components]
    required = {id_col, time_col, *components, *available}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"SOFA-2 Sepsis dependency lacks columns: {sorted(missing)}"
        )
    working = frame[[id_col, time_col, *components, *available]].copy()
    for component, receipt in zip(components, available):
        valid = working[receipt].astype("boolean").fillna(False)
        working[component] = pd.to_numeric(
            working[component], errors="coerce"
        ).where(valid)
    grouped = working.groupby(
        [id_col, time_col],
        as_index=False,
        sort=False,
        dropna=False,
    ).agg({**{component: "max" for component in components}, **{receipt: "max" for receipt in available}})
    # The primary SOFA-2 analysis imputes a patient-level missing domain to
    # its normal score of zero. Availability receipts are retained for
    # complete-case sensitivity analyses and prevent a disclaimed non-zero
    # value from entering the primary total. An entirely unsupported database
    # domain remains a structural failure rather than patient-level missingness.
    from ..scores.sepsis_sofa2 import sofa2_total_for_sepsis_delta

    grouped[score_name] = sofa2_total_for_sepsis_delta(
        grouped[components]
        .where(grouped[available].astype("boolean").fillna(False).to_numpy(), 0)
        .fillna(0)
        .sum(axis=1),
        database,
    )
    return grouped[[id_col, time_col, score_name]]


@_tags_storage_module(lambda args, kwargs: "special_concepts")
def _stream_special_extraction_batches(
    special_modules: List[str],
    database: str,
    data_path: str,
    patient_ids_filter: Dict,
    batch_size: int,
    output_dir: str,
    *,
    use_sofa2: bool,
    published_output_dir: str,
    failure_context: Optional[Dict] = None,
) -> None:
    """Derive Sepsis labels from already-streamed dependency module artifacts.

    The old path asked ``load_concepts`` to merge ``susp_inf``, ``sofa`` and
    ``sofa2`` together, which can form a huge time-indexed intermediate even
    for a tiny requested cohort.  In constrained mode the three dependency
    modules have already been published one at a time.  Filter each parquet to
    one patient batch, derive the patient-local labels, and append them.
    """
    import json
    import os
    import time

    import pandas as pd
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    if not patient_ids_filter or len(patient_ids_filter) != 1:
        raise ValueError("streamed special export requires one patient-id filter")
    id_col, all_ids = next(iter(patient_ids_filter.items()))
    # These inputs are already projected dependency parquets (id, time, one
    # score/flag), not raw SOFA source tables.  The former hard 2,000-stay cap
    # caused up to 101 full parquet filter passes for eICU even when the outer
    # streamed batch had safely handled 40k--67k stays.  Reuse that measured
    # outer boundary.  Experts can still impose a smaller independent cap.
    safe_batch_size = int(batch_size)
    raw_sepsis_batch = os.environ.get("EASYICU_SEPSIS_BATCH_SIZE")
    if raw_sepsis_batch:
        try:
            safe_batch_size = min(
                safe_batch_size,
                max(1, int(raw_sepsis_batch)),
            )
        except ValueError:
            pass
    all_ids, planned_partition_count, patient_partition_strategy = (
        _order_stream_patient_ids(
        list(all_ids),
        safe_batch_size,
        database,
        )
    )
    concepts = [
        concept
        for module_name in special_modules
        for concept in EXTRACT_MODULES.get(module_name, [])
    ]
    need_sofa1 = "sep3_sofa1" in concepts
    need_sofa2 = "sep3_sofa2" in concepts
    writers = {}
    partials = {}
    rows = {concept: 0 for concept in concepts}
    errors = []
    started = time.time()
    module_memory_sampler = _RSSPeakSampler().start()
    source_root = Path(published_output_dir)
    context = (SepsisContextRecorder(Path(output_dir), database=database, data_path=data_path)
               if need_sofa1 else None)
    batch_count = (
        (len(all_ids) + safe_batch_size - 1) // safe_batch_size if all_ids else 0
    )

    def _mark_failure_stage(stage: str, **details) -> None:
        if failure_context is None:
            return
        failure_context["stage"] = stage
        failure_context.update(details)

    _mark_failure_stage(
        "special_stream_init",
        special_batch_size=safe_batch_size,
        batch_count=batch_count,
        batch_index=None,
    )

    def _read_dependency(
        module_name: str,
        ids: List,
        *,
        value_columns: Sequence[str],
    ) -> "pd.DataFrame":
        source = source_root / f"{module_name}.parquet"
        if not source.is_file():
            # A normal module can complete successfully with zero rows (for
            # example strict suspected infection is structurally unavailable
            # in SIC).  Its collector publishes an empty, error-free module
            # manifest but deliberately leaves parquet placeholder creation to
            # the final native publisher.  Accept only that explicit state;
            # an absent/failed dependency must remain fail-closed.
            manifest_path = source_root / f"{module_name}.manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                manifest = None
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                raise SpecialDependencyError(
                    "sepsis_dependency_manifest_unreadable",
                    f"{module_name}: {type(exc).__name__}",
                    dependency_module=module_name,
                ) from exc
            if not (
                isinstance(manifest, dict)
                and manifest.get("module") == module_name
                and not manifest.get("errors")
                and not manifest.get("saved")
            ):
                raise SpecialDependencyError(
                    "sepsis_dependency_output_missing",
                    f"{module_name}: no {source.name} and no empty-success manifest",
                    dependency_module=module_name,
                )
            return pd.DataFrame(columns=[id_col, "charttime", *value_columns])
        dataset = ds.dataset(source, format="parquet")
        if module_name == "sofa1_score" and dataset.count_rows() > 0:
            _require_sofa1_time_basis(dataset.schema)
        # A selected-module refresh can combine a newly extracted producer
        # artifact (which still uses the database-native identifier) with a
        # hash-verified dependency copied from a sealed native-v2 package
        # (whose public identifier is ``stay_id``).  Resolve the identifier
        # per dependency and normalize it back to the worker's native name.
        # This is an identifier-only adapter: values and time semantics remain
        # byte-for-byte those of the sealed dependency.
        dependency_id_col = (
            id_col
            if id_col in dataset.schema.names
            else "stay_id"
            if "stay_id" in dataset.schema.names
            else None
        )
        if dependency_id_col is None:
            raise SpecialDependencyError(
                "sepsis_dependency_schema_invalid",
                f"streamed dependency {module_name} lacks patient identifier "
                f"{id_col!r} or canonical 'stay_id'",
                dependency_module=module_name,
            )
        time_column = next(
            (
                name
                for name in (
                    "charttime",
                    "time",
                    "starttime",
                    "datetime",
                    "Offset",
                    "measuredat_minutes",
                    "measuredat",
                )
                if name in dataset.schema.names
            ),
            None,
        )
        missing = set(value_columns).difference(dataset.schema.names)
        if missing or (time_column is None and module_name != "sepsis_shared"):
            raise SpecialDependencyError(
                "sepsis_dependency_schema_invalid",
                f"{module_name}: missing columns {sorted(missing)}, time axis {time_column}",
                dependency_module=module_name,
            )
        projected = [dependency_id_col, *value_columns]
        if time_column is not None:
            projected.append(time_column)
        frame = dataset.to_table(
            columns=projected,
            filter=ds.field(dependency_id_col).isin(ids),
        ).to_pandas()
        if dependency_id_col != id_col:
            frame = frame.rename(columns={dependency_id_col: id_col})
        return frame

    def _append_frame(concept: str, frame) -> None:
        if frame is None or frame.empty:
            return
        table = __import__("pyarrow").Table.from_pandas(frame, preserve_index=False)
        if concept not in writers:
            partial = Path(output_dir) / f".{concept}.partial.parquet"
            partials[concept] = partial
            writers[concept] = pq.ParquetWriter(
                partial, table.schema, compression="snappy"
            )
        writers[concept].write_table(table)
        rows[concept] += len(frame)

    def _time_column(frame):
        return next(
            (
                name
                for name in (
                    "charttime",
                    "time",
                    "starttime",
                    "datetime",
                    "Offset",
                    "measuredat_minutes",
                    "measuredat",
                )
                if name in frame.columns
            ),
            None,
        )

    def _suspicion_timeline(susp, *, source_time_col, target_time_col: str):
        """Project a validated SI timeline onto the score's time-column name."""

        if source_time_col is None:
            return pd.DataFrame(columns=[id_col, target_time_col, "susp_inf"])
        projected = susp[[id_col, source_time_col, "susp_inf"]].copy()
        if source_time_col != target_time_col:
            projected = projected.rename(columns={source_time_col: target_time_col})
        return projected

    try:
        for start in range(0, len(all_ids), safe_batch_size):
            ids = all_ids[start : start + safe_batch_size]
            batch_index = start // safe_batch_size
            _mark_failure_stage(
                "special_stream_batch_start",
                batch_index=batch_index,
                batch_count=batch_count,
                batch_start=start,
                batch_stop=start + len(ids),
                batch_ids_sha256=_sha256_bytes(
                    json.dumps(
                        [str(value) for value in ids],
                        separators=(",", ":"),
                    ).encode("utf-8")
                ),
            )
            _mark_failure_stage("special_stream_read_sepsis_shared")
            susp = _read_dependency(
                "sepsis_shared",
                ids,
                value_columns=("susp_inf",),
            )
            # No strict infection evidence means Sepsis-3 is structurally
            # unavailable, not a cohort-wide negative label.  Leave both
            # derived modules empty so the native publisher can emit typed
            # structural placeholders.
            if susp.empty:
                _mark_failure_stage("special_stream_empty_si")
                if context is not None:
                    context.record(None, susp, ids=ids, id_col=id_col,
                                   time_col=None, action="empty_si")
                continue
            if "susp_inf" not in susp.columns:
                errors.append("streamed Sepsis dependency sepsis_shared lacks susp_inf")
                continue
            suspicion_time_col = _time_column(susp)
            _mark_failure_stage("special_stream_validate_suspicion")
            _require_timed_positive_suspicion(
                susp,
                id_col=id_col,
                time_col=suspicion_time_col or "charttime",
                database=database,
            )
            # A batch without a positive timed SI event cannot yield Sepsis-3.
            # Avoid reading either multi-million-row score dependency for it.
            if not bool(susp["susp_inf"].eq(True).fillna(False).any()):
                _mark_failure_stage("special_stream_no_positive_si")
                if context is not None:
                    context.record(None, susp, ids=ids, id_col=id_col,
                                   time_col=suspicion_time_col, action="no_positive_si")
                continue
            _mark_failure_stage("special_stream_read_sofa1_score")
            sofa1 = (
                _read_dependency(
                    "sofa1_score",
                    ids,
                    value_columns=_SOFA1_COMPONENT_NAMES,
                )
                if need_sofa1
                else None
            )
            _mark_failure_stage("special_stream_read_sofa2_score")
            sofa2 = (
                _read_dependency(
                    "sofa2_score",
                    ids,
                    value_columns=(
                        *SOFA2_COMPONENT_NAMES,
                        *(
                            f"{component}_available"
                            for component in SOFA2_COMPONENT_NAMES
                        ),
                    ),
                )
                if need_sofa2
                else None
            )

            if need_sofa1 and sofa1 is not None:
                time_col = _time_column(sofa1)
                if time_col is None:
                    errors.append("streamed SOFA-1 dependency lacks a time index")
                else:
                    _mark_failure_stage("special_stream_consolidate_sofa1")
                    sofa1 = _consolidate_special_score_dependency(
                        sofa1,
                        score_name="sofa",
                        id_col=id_col,
                        time_col=time_col,
                    )
                    susp1 = _suspicion_timeline(
                        susp,
                        source_time_col=suspicion_time_col,
                        target_time_col=time_col,
                    )
                    _mark_failure_stage("special_stream_derive_sep3_sofa1")
                    frame = context.derive(
                        sofa1[[id_col, time_col, "sofa"]],
                        susp1,
                        ids=ids, id_col=id_col, time_col=time_col,
                    ).rename(columns={"sep3": "sep3_sofa1"})
                    if "sep3_sofa1" in frame.columns:
                        frame["sep3_sofa1"] = frame["sep3_sofa1"].fillna(0).astype(int)
                    _mark_failure_stage("special_stream_append_sep3_sofa1")
                    _append_frame("sep3_sofa1", frame)
            if need_sofa2 and sofa2 is not None:
                from ..scores.sepsis_sofa2 import sep3_sofa2 as _sep3_sofa2

                time_col = _time_column(sofa2)
                if time_col is None:
                    errors.append("streamed SOFA-2 dependency lacks a time index")
                else:
                    _mark_failure_stage("special_stream_consolidate_sofa2")
                    sofa2 = _consolidate_special_score_dependency(
                        sofa2,
                        score_name="sofa2",
                        id_col=id_col,
                        time_col=time_col,
                        database=database,
                    )
                    susp2 = _suspicion_timeline(
                        susp,
                        source_time_col=suspicion_time_col,
                        target_time_col=time_col,
                    )
                    _mark_failure_stage("special_stream_derive_sep3_sofa2")
                    frame = _sep3_sofa2(
                        sofa2[[id_col, time_col, "sofa2"]],
                        susp2,
                        id_cols=[id_col],
                        index_col=time_col,
                    )
                    if "sep3_sofa2" in frame.columns:
                        frame["sep3_sofa2"] = frame["sep3_sofa2"].fillna(0).astype(int)
                    _mark_failure_stage("special_stream_append_sep3_sofa2")
                    _append_frame("sep3_sofa2", frame)

        _mark_failure_stage("special_stream_finalize_outputs")
        saved = {}
        for concept, writer in writers.items():
            writer.close()
            destination = Path(output_dir) / f"{concept}.parquet"
            os.replace(partials[concept], destination)
            saved[concept] = {"path": str(destination), "rows": rows[concept]}
    except Exception:
        for writer in writers.values():
            writer.close()
        for partial in partials.values():
            partial.unlink(missing_ok=True)
        module_memory_sampler.stop()
        raise

    _mark_failure_stage("special_stream_write_manifest")
    from ..storage_layout import module_unavailability

    manifest = {
        "module": "special_concepts",
        "storage_unavailable": module_unavailability("special_concepts"),
        "saved": saved,
        "derivation_contexts": ({"sep3_sofa1": context.finish(expected_ids=all_ids)}
                                if context is not None and not errors else {}),
        "errors": errors,
        "elapsed_sec": round(time.time() - started, 1),
        "batch_size": safe_batch_size,
        "batch_count": batch_count,
        "patient_partition_strategy": patient_partition_strategy,
        "initial_planned_partition_count": planned_partition_count,
        **module_memory_sampler.stop(),
    }
    with open(os.path.join(output_dir, "_manifest.json"), "w") as handle:
        json.dump(manifest, handle)


_SPECIAL_DEPENDENCY_DIRNAME = ".special-dependencies"


class SpecialDependencyError(RuntimeError):
    """A Sepsis-3 dependency module is missing or failed; never derive around it."""

    def __init__(
        self, reason_code: str, message: str, *, dependency_module: Optional[str] = None,
    ) -> None:
        super().__init__(f"{reason_code}: {message}")
        self.reason_code = reason_code
        self.dependency_module = dependency_module


# A Sepsis-3 request without a batch size must not stage its score modules
# with an unbatched in-process load: a lone sepsis3_sofa2 on the 3000-stay
# CareVue sample was OOM-killed at 24 GiB that way (lead-r13).  The owner stages
# through its streamed module path.  The resource planner's batch (from
# cgroup-aware available memory and measured module profiles) is an upper
# bound, capped at this batch: the planner never goes below 5000 stays or the
# whole cohort, and its 3000-stay one-shot for that sample was OOM-killed at a
# 12 GiB cap while batch 1000 completed.  The cap is also the fixed batch when
# the planner cannot plan.  The derivation itself reads per-batch stay
# shards and writes one row group per batch, so its output bytes follow its
# batch; without a requested batch it uses this same fixed batch, which makes
# the output byte-identical to an explicit batch_size=1000 request.
_SPECIAL_DEFAULT_BATCH_SIZE = 1000


def _special_dependency_batch_policy(
    database: str,
    modules: Sequence[str],
    num_patients: int,
    requested_batch_size: Optional[int],
) -> Dict[str, object]:
    """Batch sizes for staging Sepsis-3 dependencies and deriving from them."""

    total = int(num_patients)
    if requested_batch_size:
        requested = min(int(requested_batch_size), total)
        return {
            "staging_batch_size": requested,
            "staging_reason_code": "explicit_batch_size",
            "derivation_batch_size": requested,
            "derivation_reason_code": "explicit_batch_size",
        }
    derivation = min(_SPECIAL_DEFAULT_BATCH_SIZE, total)
    try:
        plan = plan_extraction_resources(database, modules, total)
    except (ValueError, KeyError, OSError) as exc:
        return {
            "staging_batch_size": derivation,
            "staging_reason_code": "special_staging_fixed_batch",
            "staging_planner_error": type(exc).__name__,
            "derivation_batch_size": derivation,
            "derivation_reason_code": "special_derivation_fixed_batch",
        }
    capped = int(plan.batch_size) > derivation
    return {
        "staging_batch_size": derivation if capped else int(plan.batch_size),
        "staging_reason_code": (
            "special_staging_batch_cap" if capped else plan.reason_code
        ),
        "staging_resource_plan": plan.to_dict(),
        "derivation_batch_size": derivation,
        "derivation_reason_code": "special_derivation_fixed_batch",
    }


def _special_dependency_modules(special_modules: Sequence[str]) -> List[str]:
    if not special_modules:
        return []
    dependencies = ["sepsis_shared"]
    if any("sep3_sofa1" in EXTRACT_MODULES.get(m, []) for m in special_modules):
        dependencies.append("sofa1_score")
    if any("sep3_sofa2" in EXTRACT_MODULES.get(m, []) for m in special_modules):
        dependencies.append("sofa2_score")
    return dependencies


def _stage_special_dependencies(
    modules: Sequence[str],
    *,
    staging_dir: Union[str, Path],
    published_output_dir: Optional[str],
    group_output_root: Optional[str],
    produce: Callable[[str, Path], None],
) -> Dict[str, str]:
    """Lay out each dependency module the way the streamed Sepsis-3 path reads it.

    ``<module>.parquet`` (or the empty-module manifest) comes from, in order:
    the published output, this worker group's own module output, or a private
    extraction by the module owner.  A failed or missing module raises.
    Returns where each module came from.
    """
    import json

    staging = Path(staging_dir)
    staging.mkdir(parents=True, exist_ok=True)
    sources: Dict[str, str] = {}

    def _link(source: Path, target: Path) -> None:
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(source.resolve(), target)

    for module in modules:
        target = staging / f"{module}.parquet"
        manifest_target = staging / f"{module}.manifest.json"
        source_dir = Path(group_output_root) / module if group_output_root else None
        has_group_output = source_dir is not None and source_dir.is_dir()
        if published_output_dir and not has_group_output:
            published = Path(published_output_dir) / f"{module}.parquet"
            if published.exists():
                _link(published, target)
                sources[module] = "published"
                continue
            published_manifest = Path(published_output_dir) / f"{module}.manifest.json"
            try:
                manifest = json.loads(published_manifest.read_text(encoding="utf-8"))
            except FileNotFoundError:
                manifest = None
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                # A published manifest that cannot be read is not "unpublished":
                # re-deriving here would replace the published module silently.
                raise SpecialDependencyError(
                    "sepsis_dependency_manifest_unreadable",
                    f"{module}: {type(exc).__name__}",
                    dependency_module=module,
                ) from exc
            if (
                isinstance(manifest, dict)
                and manifest.get("module") == module
                and not manifest.get("errors")
                and not manifest.get("saved")
            ):
                manifest_target.write_text(
                    json.dumps({"module": module, "saved": {}, "errors": []}),
                    encoding="utf-8",
                )
                sources[module] = "published"
                continue
            if manifest is not None:
                raise SpecialDependencyError(
                    "sepsis_dependency_output_missing",
                    f"{module}: published manifest without a usable parquet",
                    dependency_module=module,
                )
        sources[module] = "group_output"
        if not has_group_output:
            source_dir = staging / "_produced" / module
            source_dir.mkdir(parents=True, exist_ok=True)
            produce(module, source_dir)
            sources[module] = "produced"
        try:
            manifest = json.loads((source_dir / "_manifest.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
            raise SpecialDependencyError(
                "sepsis_dependency_manifest_missing", module, dependency_module=module,
            ) from exc
        if manifest.get("errors"):
            raise SpecialDependencyError(
                "sepsis_dependency_module_failed",
                module,
                dependency_module=module,
            )
        info = (manifest.get("saved") or {}).get(module)
        if info:
            path = Path(str(info.get("path") or ""))
            if not path.is_file():
                raise SpecialDependencyError(
                    "sepsis_dependency_output_missing", module, dependency_module=module,
                )
            _link(path, target)
        else:
            manifest_target.write_text(
                json.dumps({"module": module, "saved": {}, "errors": []}),
                encoding="utf-8",
            )
    return sources


def _run_special_extraction(
    special_modules: List[str],
    database: str,
    data_path: str,
    patient_ids_filter: Optional[Dict],
    batch_size: Optional[int],
    output_dir: str,
    use_sofa2: bool = False,
    stream_output_batches: bool = False,
    published_output_dir: Optional[str] = None,
    failure_context: Optional[Dict] = None,
    group_output_root: Optional[str] = None,
) -> None:
    """加载特殊概念（Sepsis-3 等）并写入 parquet + _manifest.json。

    sep3_sofa1/sep3_sofa2 always derive from the published-form score module
    outputs (sepsis_shared, sofa1_score, sofa2_score) through one streamed
    derivation, whatever the execution mode: published files, this group's own
    module outputs, or a private extraction by the module owner.
    """
    import json
    import shutil

    if failure_context is not None:
        failure_context["stage"] = "special_dependency_discovery"
    dependency_root = Path(published_output_dir or output_dir)
    required_dependency_modules = _special_dependency_modules(special_modules)

    def _published(module: str) -> bool:
        # Published as a parquet, or as the empty-success manifest the
        # streamed reader accepts for a module that completed with zero rows.
        if group_output_root and (Path(group_output_root) / module).is_dir():
            return False   # this run's producer owns the dependency
        if (dependency_root / f"{module}.parquet").is_file():
            return True
        try:
            manifest = json.loads(
                (dependency_root / f"{module}.manifest.json").read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            return False
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            raise SpecialDependencyError(
                "sepsis_dependency_manifest_unreadable",
                f"{module}: {type(exc).__name__}",
                dependency_module=module,
            ) from exc
        return (
            isinstance(manifest, dict)
            and manifest.get("module") == module
            and not manifest.get("errors")
            and not manifest.get("saved")
        )

    published_dependencies_ready = all(
        _published(module) for module in required_dependency_modules
    )

    # Streamed derivation reads published dependency outputs. When they are
    # not published yet (the score modules ran earlier in this worker group,
    # whose outputs are collected only after the group ends), the staging
    # owner below lays out this group's own outputs, or a private extraction,
    # exactly as they will be published. Reading the unpublished directory
    # failed with sepsis_dependency_output_missing in grouped streamed runs.
    if published_dependencies_ready:
        if failure_context is not None:
            failure_context["stage"] = "special_stream_dispatch"
        cohort = list(next(iter(patient_ids_filter.values()))) if patient_ids_filter else []
        if not cohort:
            raise SpecialDependencyError(
                "sepsis_special_cohort_missing",
                "Sepsis-3 export needs the explicit patient cohort",
            )
        # Published dependencies without a batch size (a one-shot run whose
        # score modules were already published) derive in the owner's
        # derivation batches; the rows do not depend on the batch size.
        derivation_batch_size = (
            int(batch_size)
            if batch_size
            else int(
                _special_dependency_batch_policy(
                    database, required_dependency_modules, len(cohort), None
                )["derivation_batch_size"]
            )
        )
        _stream_special_extraction_batches(
            special_modules,
            database,
            data_path,
            patient_ids_filter,
            derivation_batch_size,
            output_dir,
            use_sofa2=use_sofa2,
            published_output_dir=published_output_dir or output_dir,
            failure_context=failure_context,
        )
        return

    # No published dependency: derive Sepsis-3 from the score *module
    # outputs*, never from a separate recomputation.  The former in-process
    # branch recomputed ``sofa2`` through load_concepts and left an unscored
    # hour NA, which moved the delta baseline and so the onset (lead-r13 p9b:
    # the same CareVue cohort gave about 930 rows in-process and 929 streamed).
    # Modules produced earlier in this worker's group are staged exactly as
    # they will be published; a dependency not produced here is extracted by
    # its module owner into a private directory first.
    if failure_context is not None:
        failure_context["stage"] = "special_stage_dependencies"
    cohort = list(next(iter(patient_ids_filter.values()))) if patient_ids_filter else []
    if not cohort:
        raise SpecialDependencyError(
            "sepsis_special_cohort_missing",
            "Sepsis-3 export needs the explicit patient cohort",
        )
    staging = Path(output_dir) / _SPECIAL_DEPENDENCY_DIRNAME
    policy = _special_dependency_batch_policy(
        database, required_dependency_modules, len(cohort), batch_size
    )

    def _produce(module: str, target: Path) -> None:
        # The module owner's streamed path: bounded patient batches appended
        # to one module parquet, the path the planner's measured profiles
        # describe.  The shared loader cache is released after each module so
        # staged modules do not accumulate source tables in this process.
        from .concepts import clear_global_loader

        try:
            _run_module_extraction(
                module,
                EXTRACT_MODULES[module],
                database,
                data_path,
                patient_ids_filter,
                int(policy["staging_batch_size"]),
                str(target),
                use_sofa2=use_sofa2,
                stream_output_batches=True,
            )
        finally:
            clear_global_loader()

    try:
        sources = _stage_special_dependencies(
            required_dependency_modules,
            staging_dir=staging,
            published_output_dir=published_output_dir,
            group_output_root=group_output_root,
            produce=_produce,
        )
        _stream_special_extraction_batches(
            special_modules,
            database,
            data_path,
            patient_ids_filter,
            int(policy["derivation_batch_size"]),
            output_dir,
            use_sofa2=use_sofa2,
            published_output_dir=str(staging),
            failure_context=failure_context,
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    manifest_path = Path(output_dir) / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dependency_staging"] = {
        **policy,
        "dependency_sources": sources,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


_EXTRACTION_WORKER_FAILURE_SCHEMA = "easyicu.extraction_worker_failure/1"
_EXTRACTION_WORKER_FAILURE_DIRNAME = ".easyicu-failures"


def _sha256_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _failure_output_inventory(root: Union[str, Path]) -> tuple[List[Dict], str]:
    """Hash files that survived a failed worker without inventing file metadata."""
    import hashlib
    import json

    root_path = Path(root)
    entries: List[Dict] = []
    if root_path.is_dir():
        for path in sorted(root_path.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            try:
                relative = path.relative_to(root_path).as_posix()
            except ValueError:
                continue
            if relative == _EXTRACTION_WORKER_FAILURE_DIRNAME or relative.startswith(
                f"{_EXTRACTION_WORKER_FAILURE_DIRNAME}/"
            ):
                continue
            digest = hashlib.sha256()
            try:
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                size = path.stat().st_size
            except OSError as exc:
                entries.append(
                    {
                        "file": relative,
                        "bytes": None,
                        "sha256": None,
                        "hash_error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            entries.append(
                {"file": relative, "bytes": size, "sha256": digest.hexdigest()}
            )
    canonical = json.dumps(
        entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return entries, _sha256_bytes(canonical)


def _capture_worker_failure(
    output_root: Union[str, Path],
    *,
    database: str,
    phase: str,
    modules: Sequence[str],
    special_modules: Sequence[str],
    batch_size: Optional[int],
    stream_output_batches: bool,
    retry_attempt: int,
    failure_context: Optional[Mapping[str, object]] = None,
) -> Optional[str]:
    """Persist an in-worker traceback before the parent removes its temp tree."""
    import datetime as _datetime
    import json
    import sys
    import time
    exception_type, exception, _ = sys.exc_info()
    traceback_text = _serialize_worker_failure(exception, traceback_only=True)
    probe_root = Path(output_root)
    partial_outputs, partial_outputs_sha256 = _failure_output_inventory(probe_root)
    failure_id = f"{time.time_ns()}-{os.getpid()}"
    record: Dict[str, object] = {
        "schema_version": _EXTRACTION_WORKER_FAILURE_SCHEMA,
        "failure_id": failure_id,
        "created_at": _datetime.datetime.now(_datetime.timezone.utc).isoformat(),
        "observed_by": "extraction_worker",
        "database": database,
        "phase": phase,
        "modules": list(modules),
        "special_modules": list(special_modules),
        "batch_size": batch_size,
        "stream_output_batches": bool(stream_output_batches),
        "retry_attempt": int(retry_attempt),
        "worker_pid": os.getpid(),
        "exception_type": exception_type.__name__ if exception_type else None,
        "memory_exhausted": _is_memory_exception(sys.exc_info()[1]),
        "traceback": traceback_text,
        "traceback_sha256": _sha256_bytes(traceback_text.encode("utf-8")),
        "partial_outputs": partial_outputs,
        "partial_outputs_sha256": partial_outputs_sha256,
        "private": True,
        "external_llm_allowed": False,
    }
    if isinstance(exception, SpecialDependencyError):
        record["reason_code"] = exception.reason_code
        record["dependency_module"] = exception.dependency_module
    if failure_context:
        allowed_failure_context = {
            "stage",
            "module",
            "batch_index",
            "batch_count",
            "batch_start",
            "batch_stop",
            "batch_ids_sha256",
            "special_batch_size",
        }
        record.update(
            {
                key: value
                for key, value in failure_context.items()
                if key in allowed_failure_context
            }
        )
    try:
        record["runtime_provenance"] = _native_export_runtime_provenance(source_name=database)
    except Exception as exc:
        record["runtime_provenance"] = {
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    failure_dir = probe_root / _EXTRACTION_WORKER_FAILURE_DIRNAME
    failure_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = failure_dir / f"worker-failure-{failure_id}.json"
    temporary = failure_dir / f".worker-failure-{failure_id}.tmp"
    temporary.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return str(destination)


def _persist_worker_failures(
    *,
    output_dir: Optional[str],
    temp_root: Union[str, Path],
    database: str,
    group_modules: Sequence[str],
    group_special: Sequence[str],
    failed_modules: Sequence[str],
    special_incomplete: bool,
    worker_exit_code: Optional[int],
    batch_size: Optional[int],
    stream_output_batches: bool,
    retry_attempt: int,
) -> List[Dict[str, object]]:
    """Seal worker failure records after join and before temporary cleanup."""
    import datetime as _datetime
    import json
    import time

    temp_path = Path(temp_root)
    partial_outputs, partial_outputs_sha256 = _failure_output_inventory(temp_path)
    source_dir = temp_path / _EXTRACTION_WORKER_FAILURE_DIRNAME
    records: List[Dict[str, object]] = []
    if source_dir.is_dir():
        for source in sorted(source_dir.glob("worker-failure-*.json")):
            try:
                record = json.loads(source.read_text(encoding="utf-8"))
            except Exception as exc:
                record = {
                    "schema_version": _EXTRACTION_WORKER_FAILURE_SCHEMA,
                    "failure_id": f"unreadable-{time.time_ns()}-{os.getpid()}",
                    "observed_by": "extraction_worker",
                    "database": database,
                    "phase": "worker_failure_record",
                    "modules": list(group_modules),
                    "special_modules": list(group_special),
                    "exception_type": type(exc).__name__,
                    "traceback": f"failed to read worker failure record: {exc}",
                }
            records.append(record)
    if not records:
        records.append(
            {
                "schema_version": _EXTRACTION_WORKER_FAILURE_SCHEMA,
                "failure_id": f"parent-{time.time_ns()}-{os.getpid()}",
                "created_at": _datetime.datetime.now(
                    _datetime.timezone.utc
                ).isoformat(),
                "observed_by": "parent_extraction",
                "database": database,
                "phase": (
                    "special_extraction"
                    if special_incomplete
                    else (str(failed_modules[0]) if failed_modules else "group_worker")
                ),
                "modules": list(group_modules),
                "special_modules": list(group_special),
                "exception_type": None,
                "traceback": None,
                "traceback_sha256": None,
                "failure_kind": "worker_exit_without_failure_record",
            }
        )

    persisted: List[Dict[str, object]] = []
    durable_dir = (
        Path(output_dir) / _EXTRACTION_WORKER_FAILURE_DIRNAME
        if output_dir is not None
        else None
    )
    if durable_dir is not None:
        durable_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    for record in records:
        record.update(
            {
                "worker_exit_code": worker_exit_code,
                "attempt": int(retry_attempt) + 1,
                "retry_attempt": int(retry_attempt),
                "batch_size": batch_size,
                "stream_output_batches": bool(stream_output_batches),
                "failed_modules": list(failed_modules),
                "special_incomplete": bool(special_incomplete),
                "partial_outputs": partial_outputs,
                "partial_outputs_sha256": partial_outputs_sha256,
                "private": True,
                "external_llm_allowed": False,
            }
        )
        traceback_text = record.get("traceback")
        if isinstance(traceback_text, str):
            record["traceback_sha256"] = _sha256_bytes(
                traceback_text.encode("utf-8")
            )
        payload = json.dumps(
            record, indent=2, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
        summary: Dict[str, object] = {
            "failure_id": record.get("failure_id"),
            "phase": record.get("phase"),
            "modules": record.get("modules", []),
            "special_modules": record.get("special_modules", []),
            "worker_exit_code": worker_exit_code,
            "exception_type": record.get("exception_type"),
            "memory_exhausted": record.get("memory_exhausted") is True,
            "traceback_sha256": record.get("traceback_sha256"),
            "partial_outputs_sha256": partial_outputs_sha256,
            "file": None,
            "sha256": _sha256_bytes(payload),
            "bytes": len(payload),
        }
        if record.get("exception_type") == "SpecialDependencyError":
            summary["reason_code"] = record.get("reason_code")
            summary["dependency_module"] = record.get("dependency_module")
        if durable_dir is not None:
            destination = durable_dir / f"worker-failure-{record['failure_id']}.json"
            temporary = destination.with_name(f".{destination.name}.tmp")
            temporary.write_bytes(payload)
            os.replace(temporary, destination)
            try:
                summary["file"] = destination.relative_to(Path(output_dir)).as_posix()
            except ValueError:
                summary["file"] = str(destination)
        else:
            summary["traceback"] = traceback_text
        persisted.append(summary)
    return persisted


def _extract_special_worker(
    special_modules: List[str],
    database: str,
    data_path: str,
    patient_ids_filter: Optional[Dict] = None,
    batch_size: Optional[int] = None,
    output_dir: str = "",
):
    """（兼容包装）特殊概念子进程入口 — 参见 _extract_module_group_worker。"""
    _extract_worker_env_setup(data_path)
    _run_special_extraction(
        special_modules,
        database,
        data_path,
        patient_ids_filter,
        batch_size,
        output_dir,
    )


def _extraction_keep_cache_enabled() -> bool:
    return os.environ.get("EASYICU_EXTRACTION_KEEP_CACHE") == "1"


def _extract_module_group_worker(
    module_specs: List[tuple],
    special_modules: List[str],
    database: str,
    data_path: str,
    patient_ids_filter: Optional[Dict],
    batch_size: Optional[int],
    output_root: str,
    use_sofa2: bool,
    stream_output_batches: bool = False,
    published_output_dir: Optional[str] = None,
    adaptive_stream_batches: bool = False,
    resource_budget_mb: Optional[float] = None,
    max_workers: Optional[int] = None,
    resolver_pool_config: Optional[Dict] = None,
    stay_binding: Optional[Dict] = None,
    *,
    stop_bound: bool = False,
    batch_workers: int = 1,
    batch_worker_limits: Optional[Dict] = None,
):
    """在一个子进程中顺序提取一组共享源表的模块。

    ``stay_binding`` is the extraction run's source binding; every module of
    the group verifies against it (``storage_binding``).

    组内模块共享加载器。设置 EASYICU_EXTRACTION_KEEP_CACHE=1 可跨调用保留 raw/table 缓存。

    module_specs: [(module_name, [concepts...]), ...]，每个模块写
    ``output_root/<module_name>/``；特殊模块写 ``output_root/_special/``。

    ``resolver_pool_config`` is the parent's frozen pool size and wait; the
    worker adopts it, so the run's recorded values are the worker's.
    """
    import os
    import traceback
    from contextlib import nullcontext

    if resource_budget_mb is not None:
        _prepare_budgeted_worker_directory(output_root)

    if resolver_pool_config is not None:
        from easyicu.resolver_pool import adopt_resolver_pool_config

        adopt_resolver_pool_config(resolver_pool_config)
    group_modules = [module for module, _ in module_specs] + special_modules
    cohort_size = len(next(iter((patient_ids_filter or {}).values()), ()))
    if stop_bound or _stop_bound_execution(database, group_modules, cohort_size, resource_budget_mb):
        _extract_worker_env_setup(data_path, resource_budget_mb, max_workers=max_workers, stop_bound=True)
    elif max_workers is None:
        _extract_worker_env_setup(data_path, resource_budget_mb)
    else:
        _extract_worker_env_setup(data_path, resource_budget_mb, max_workers=max_workers)
    from easyicu.api import keep_cache as _keep_cache
    from easyicu.storage_binding import binding_unit

    needs_loader = special_modules or any(name != FIRST_IN_HOSP_FROZEN for name, _ in module_specs)
    cache = _keep_cache(database=database, data_path=data_path, use_sofa2=use_sofa2,
                        _retain_source_cache=_extraction_keep_cache_enabled()) if needs_loader else nullcontext()
    with binding_unit(stay_binding), cache as _loader:
        for module_name, concepts in module_specs:
            out_dir = os.path.join(output_root, module_name)
            os.makedirs(out_dir, exist_ok=True)
            failure_context = {
                "stage": "module_dispatch",
                "module": module_name,
                "batch_index": None,
                "batch_count": None,
            }
            try:
                _run_module_extraction(
                    module_name,
                    concepts,
                    database,
                    data_path,
                    patient_ids_filter,
                    batch_size,
                    out_dir,
                    use_sofa2=use_sofa2,
                    loader=_loader,
                    stream_output_batches=stream_output_batches,
                    adaptive_stream_batches=adaptive_stream_batches,
                    **({"batch_workers": batch_workers, "batch_worker_limits": batch_worker_limits}
                       if batch_workers > 1 else {}),
                )
            except Exception:
                # _run_module_extraction 已内部捕获常规异常并写 manifest；
                # 这里兜底保证一个模块的意外崩溃不拖垮组内后续模块。
                try:
                    _capture_worker_failure(
                        output_root,
                        database=database,
                        phase="module",
                        modules=[module_name],
                        special_modules=[],
                        batch_size=batch_size,
                        stream_output_batches=stream_output_batches,
                        retry_attempt=0,
                        failure_context=failure_context,
                    )
                except Exception:
                    traceback.print_exc()
                traceback.print_exc()
        if special_modules:
            sp_dir = os.path.join(output_root, _SPECIAL_OUTPUT_DIRNAME)
            os.makedirs(sp_dir, exist_ok=True)
            failure_context = {
                "stage": "special_dispatch",
                "batch_index": None,
                "batch_count": None,
            }
            try:
                _run_special_extraction(
                    special_modules,
                    database,
                    data_path,
                    patient_ids_filter,
                    batch_size,
                    sp_dir,
                    use_sofa2=use_sofa2,
                    stream_output_batches=stream_output_batches,
                    published_output_dir=published_output_dir,
                    failure_context=failure_context,
                    group_output_root=output_root,
                )
            except Exception:
                try:
                    _capture_worker_failure(
                        output_root,
                        database=database,
                        phase="special_extraction",
                        modules=[],
                        special_modules=list(special_modules),
                        batch_size=batch_size,
                        stream_output_batches=stream_output_batches,
                        retry_attempt=0,
                        failure_context=failure_context,
                    )
                except Exception:
                    traceback.print_exc()
                traceback.print_exc()


# 分组亲和表：同组模块共享同一批重源表（chartevents/labevents/inputevents
# 家族），或互为依赖（SOFA 闭包）。分组只影响“哪些模块共用一个子进程 +
# keep_cache”，不改变模块内容、输出布局或模块顺序语义。
_EXTRACT_MODULE_GROUP_AFFINITY: List[List[str]] = [
    # chartevents / nursecharting 家族
    ["vitals", "neurological", "respiratory", "ventilator"],
    # 入科级小表（icustays/admissions/patients）
    ["demographics", "outcome"],
    # labevents 家族
    ["blood_gas", "chemistry", "hematology", "renal_urine_chem", "renal"],
    # inputevents / prescriptions 家族
    ["vasopressors", "medications", "circulatory"],
    # 评分闭包：SOFA 组件被 sofa1/sofa2 共享，sep3_* 复用 susp_inf+sofa/sofa2
    ["other_scores", "sepsis_shared", "sofa1_score", "sofa2_score"],
]


def _group_modules_for_extraction(
    normal_modules: List[str],
    special_modules: List[str],
    group_modules: bool = True,
) -> List[Dict[str, List[str]]]:
    """把请求的模块划分为子进程组。

    返回 [{'modules': [...], 'special': [...]}, ...]。group_modules=False
    时退化为每模块一组（旧行为）。未出现在亲和表中的新模块各自成组。
    特殊模块（Sepsis-3）挂到评分组上（若本次请求包含评分组），使
    susp_inf/sofa/sofa2 命中组内缓存；否则单独成组。
    """
    if not group_modules:
        groups: List[Dict[str, List[str]]] = [
            {"modules": [m], "special": []} for m in normal_modules
        ]
        if special_modules:
            groups.append({"modules": [], "special": list(special_modules)})
        return groups

    groups = []
    assigned = set()
    for affinity in _EXTRACT_MODULE_GROUP_AFFINITY:
        members = [m for m in normal_modules if m in affinity]
        if members:
            groups.append({"modules": members, "special": []})
            assigned.update(members)
    for m in normal_modules:
        if m not in assigned:
            groups.append({"modules": [m], "special": []})

    if special_modules:
        target = next(
            (
                g
                for g in groups
                if any(
                    m in ("sofa1_score", "sofa2_score", "sepsis_shared")
                    for m in g["modules"]
                )
            ),
            None,
        )
        if target is None:
            groups.append({"modules": [], "special": list(special_modules)})
        else:
            target["special"] = list(special_modules)
    return groups


_GROUPING_MIN_HOST_MEMORY_MB = 24 * 1024
_GROUPING_MIN_CACHE_BUDGET_MB = 4096


def _resolve_extraction_grouping(
    group_modules: bool,
    stream_output_batches: bool,
    *,
    environment: Optional[Dict[str, str]] = None,
    total_memory_mb: Optional[float] = None,
) -> tuple[bool, str]:
    """Choose the safe grouping mode for the current memory contract.

    Sharing source-table caches across related modules is faster on a server,
    but real full-database profiling found 17--28 GiB process-tree peaks even
    with a bounded cache. A 16 GiB workstation must therefore isolate modules
    into separate subprocesses while still loading the full patient cohort
    once per module. Experts can force either mode with
    ``EASYICU_EXTRACT_GROUPING=1`` or ``=0``.
    """
    if not group_modules:
        return False, "disabled_by_argument"
    if stream_output_batches:
        return False, "streamed_batch_writer"

    env = os.environ if environment is None else environment
    raw_override = str(env.get("EASYICU_EXTRACT_GROUPING", "")).strip().lower()
    if raw_override in {"0", "off", "false", "no"}:
        return False, "disabled_by_environment"
    if raw_override in {"1", "on", "true", "yes"}:
        return True, "forced_by_environment"

    raw_cache_budget = env.get("EASYICU_CACHE_BUDGET_MB")
    if raw_cache_budget is not None:
        try:
            cache_budget_mb = float(raw_cache_budget)
        except (TypeError, ValueError):
            cache_budget_mb = None
        if (
            cache_budget_mb is not None
            and 0 < cache_budget_mb <= _GROUPING_MIN_CACHE_BUDGET_MB
        ):
            return False, "constrained_cache_budget"

    if total_memory_mb is None:
        try:
            import psutil

            total_memory_mb = psutil.virtual_memory().total / (1024**2)
        except Exception:
            # Fail safe when host capacity cannot be established.
            total_memory_mb = 16 * 1024
    if total_memory_mb <= _GROUPING_MIN_HOST_MEMORY_MB:
        return False, "low_memory_host"
    return True, "shared_cache_speed_path"


_NATIVE_EXPORT_SCHEMA_V2 = "easyicu_native_export_v2"
_NATIVE_EXPORT_ID_COLUMNS = (
    "stay_id",
    "patientunitstayid",
    "icustay_id",
    "admissionid",
    "patientid",
    "CaseID",
)

_NATIVE_EXPORT_OWNER_RECEIPT_SUFFIXES = ("_observed", "_available")
_SOFA1_COMPONENT_NAMES = (
    "sofa_resp",
    "sofa_coag",
    "sofa_liver",
    "sofa_cardio",
    "sofa_cns",
    "sofa_renal",
)

# Event status and event time are different physical claims.  The outcome
# module is published at the stay-level ICU-admission coordinate (charttime=0),
# but selected event concepts still carry an owner-authorized event timestamp
# before that normalization.  Preserve that timestamp as a typed companion
# rather than overloading the module-wide charttime column.
_NATIVE_EXPORT_EVENT_TIME_COMPANIONS = {DEATH_STATUS: DEATH_TIME_COMPANION}

# Each source's death time is labelled by ``utils.death_time_semantics``, which
# owns the labels and whether an hour can be read from each.


def _native_export_physical_value_columns(
    requested_concepts: Sequence[str],
    available_columns: Sequence[str] = (),
) -> List[str]:
    """Return public values plus owner-issued physical receipt companions.

    SOFA-2 owns the distinction between directly observed, owner-LOCF
    available, and unavailable component values.  Native-v2 must preserve
    those receipts as physical companion columns even though they are not
    independently selectable public concepts. Urine windows also own source
    availability receipts, expressed in ICU-relative hours, and source-item
    values accompany their pooled measurement without becoming public concepts.
    """

    from ..concept.c565_renal_history import CAREVUE_HISTORY_RECEIPT_COLUMNS, FIELDS
    from ..concept_output_sources import SOURCE_ITEM_OUTPUT_COLUMNS, SPECIMEN_STATUS_OUTPUT_COLUMNS
    from ..scores.urine_output import urine_availability_columns

    columns: List[str] = []
    for raw_concept in requested_concepts:
        concept = str(raw_concept)
        columns.append(concept)
        columns.extend(urine_availability_columns(concept))
        columns.extend(SOURCE_ITEM_OUTPUT_COLUMNS.get(concept, ()))
        columns.extend(SPECIMEN_STATUS_OUTPUT_COLUMNS.get(concept, ()))
        event_time = _NATIVE_EXPORT_EVENT_TIME_COMPANIONS.get(concept)
        if event_time is not None:
            columns.append(event_time)
        if concept.startswith("sofa2"):
            columns.extend(
                f"{concept}{suffix}" for suffix in _NATIVE_EXPORT_OWNER_RECEIPT_SUFFIXES
            )
    if {"sofa2", *SOFA2_COMPONENT_NAMES}.issubset(requested_concepts):
        columns.append(SOFA2_ALL_COMPONENTS_MISSING)
    if set(FIELDS).intersection(requested_concepts):
        columns.extend(column for column in CAREVUE_HISTORY_RECEIPT_COLUMNS if column in available_columns)
    return list(dict.fromkeys(columns))


def _native_export_storage_kind(concept_id: str, dictionary) -> str:
    """Return the deterministic physical type family for one public concept."""
    from ..concept.c565_renal_history import CAREVUE_HISTORY_RECEIPT_COLUMNS
    from ..concept.catalog import CONCEPT_DICTIONARY
    from ..concept_output_sources import SPECIMEN_STATUS_OUTPUT_COLUMNS

    if concept_id in CAREVUE_HISTORY_RECEIPT_COLUMNS or any(
        concept_id in columns for columns in SPECIMEN_STATUS_OUTPUT_COLUMNS.values()
    ):
        return "string"
    if concept_id == "stay_order":
        return "int64"
    if concept_id == SOFA2_ALL_COMPONENTS_MISSING or any(
        str(concept_id).endswith(suffix)
        for suffix in _NATIVE_EXPORT_OWNER_RECEIPT_SUFFIXES
    ):
        return "boolean"

    definition = dictionary.get(concept_id)
    raw_class_name = getattr(definition, "class_name", None)
    if isinstance(raw_class_name, (list, tuple, set, frozenset)):
        class_names = {
            str(value).strip() for value in raw_class_name if str(value).strip()
        }
    elif raw_class_name is None:
        class_names = set()
    else:
        class_names = {str(raw_class_name).strip()}
    catalog_unit = SUPPORT_MODULE_UNITS.get(
        concept_id, CONCEPT_DICTIONARY.get(concept_id, ("", "", ""))[2]
    )
    if "lgl_cncpt" in class_names or str(catalog_unit).strip().lower() == "boolean":
        return "boolean"
    if (
        class_names.intersection({"fct_cncpt", "chr_cncpt"})
        or str(catalog_unit).strip().lower() in {"category", "state"}
        or concept_id == "avpu"
    ):
        return "string"
    return "float64"


def _canonicalise_native_export_frame(
    frame,
    *,
    module: str,
    requested_concepts: List[str],
    dictionary,
    database: Optional[str] = None,
):
    """Project one native package file onto the cross-database physical schema.

    Native-v2 normally exposes ``stay_id`` and relative ``charttime``.
    Stay-grain support omits the time coordinate. The frozen first-in-hospital
    predicate retains its source-native key. Requested concepts follow catalog
    order, with typed placeholders for structurally unavailable concepts.
    """
    import numpy as np
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("native export canonicalisation requires a DataFrame")
    if frame.columns.duplicated().any():
        raise ValueError("native export frame has duplicate physical columns")

    candidates = [column for column in _NATIVE_EXPORT_ID_COLUMNS if column in frame]
    if not candidates:
        raise ValueError("native export frame has no ICU-stay identity column")
    identity = "stay_id" if "stay_id" in candidates else candidates[0]

    canonical = pd.DataFrame(index=frame.index)
    identity_values = pd.to_numeric(frame[identity], errors="coerce")
    if bool(identity_values.isna().any()):
        raise ValueError(
            f"native export identity '{identity}' contains missing or non-numeric values"
        )
    if module == FIRST_IN_HOSP_FROZEN:
        native_key = DATABASE_ID_CONFIG[database]["id_col"]
        if not pd.api.types.is_integer_dtype(identity_values):
            raise ValueError(f"{module}: stay identifiers must be integers")
        canonical[native_key] = identity_values.astype("int64")
    else:
        identity_float = identity_values.astype("float64")
        if bool((identity_float != np.floor(identity_float)).any()):
            raise ValueError(f"native export identity '{identity}' is not integer-valued")
        canonical["stay_id"] = identity_float.astype("int64")

    if module != "demographics" and module not in STAY_GRAIN_SUPPORT_MODULES:
        if "charttime" in frame:
            charttime = pd.to_numeric(frame["charttime"], errors="coerce")
            invalid = frame["charttime"].notna() & charttime.isna()
            if bool(invalid.any()):
                raise ValueError(
                    "native export charttime must be relative numeric ICU hours"
                )
            canonical["charttime"] = charttime.astype("float64")
        else:
            canonical["charttime"] = pd.Series(
                np.nan, index=frame.index, dtype="float64"
            )

    normalized_database = str(database or "").strip().lower()
    for concept in _native_export_physical_value_columns(requested_concepts, frame.columns):
        kind = _native_export_storage_kind(concept, dictionary)
        if (
            concept == "death_time"
            and concept not in frame
            and module == "outcome"
            and "death" in canonical
        ):
            if (
                not normalized_database
                or normalized_database in _NATIVE_EXPORT_DEATH_TIME_SEMANTICS
            ):
                event = canonical["death"].astype("boolean").fillna(False)
                canonical[concept] = (
                    canonical["charttime"].where(event).astype("float64")
                )
            else:
                canonical[concept] = pd.Series(
                    np.nan, index=frame.index, dtype="float64"
                )
            continue
        if concept not in frame:
            if kind == "boolean":
                canonical[concept] = pd.Series(
                    pd.NA, index=frame.index, dtype="boolean"
                )
            elif kind == "string":
                canonical[concept] = pd.Series(pd.NA, index=frame.index, dtype="string")
            elif kind == "int64":
                canonical[concept] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
            else:
                canonical[concept] = pd.Series(
                    np.nan, index=frame.index, dtype="float64"
                )
            continue

        source = frame[concept]
        if kind == "boolean":
            if pd.api.types.is_bool_dtype(source.dtype):
                canonical[concept] = source.astype("boolean")
                continue
            numeric = pd.to_numeric(source, errors="coerce")
            invalid = source.notna() & numeric.isna()
            invalid |= numeric.notna() & ~numeric.isin((0, 1))
            if bool(invalid.any()):
                raise ValueError(
                    f"native export logical concept '{concept}' contains values "
                    "outside {0, 1, missing}"
                )
            canonical[concept] = numeric.astype("boolean")
        elif kind == "string":
            canonical[concept] = source.astype("string")
        elif kind == "int64":
            canonical[concept] = source.astype("Int64")
        else:
            numeric = pd.to_numeric(source, errors="coerce")
            invalid = source.notna() & numeric.isna()
            if bool(invalid.any()):
                raise ValueError(
                    f"native export numeric concept '{concept}' contains non-numeric values"
                )
            canonical[concept] = numeric.astype("float64")

    return _recompute_native_derived_score_aggregates_frame(
        canonical,
        module=module,
        requested_concepts=requested_concepts,
        database=normalized_database,
    )


def _restore_native_export_storage_dtypes(
    frame,
    *,
    requested_concepts: List[str],
    dictionary,
):
    """Restore the exact native-v2 dtypes after row-grain aggregation."""
    import pandas as pd

    frame["stay_id"] = pd.to_numeric(frame["stay_id"], errors="raise").astype("int64")
    if "charttime" in frame:
        frame["charttime"] = pd.to_numeric(frame["charttime"], errors="coerce").astype(
            "float64"
        )
    for concept in _native_export_physical_value_columns(requested_concepts, frame.columns):
        kind = _native_export_storage_kind(concept, dictionary)
        if kind == "boolean":
            frame[concept] = frame[concept].astype("boolean")
        elif kind == "string":
            frame[concept] = frame[concept].astype("string")
        else:
            frame[concept] = pd.to_numeric(frame[concept], errors="coerce").astype(
                "float64"
            )
    return frame


def _native_sofa2_aggregate_dependencies_present(
    requested_concepts: Sequence[str],
    columns: Sequence[str],
) -> bool:
    """Return whether a native frame can deterministically rebuild SOFA-2."""

    required = set(SOFA2_COMPONENT_NAMES)
    required_receipts = {
        f"{component}_{suffix}"
        for component in SOFA2_COMPONENT_NAMES
        for suffix in ("observed", "available")
    }
    return (
        "sofa2" in requested_concepts
        and required.issubset(requested_concepts)
        and required.union(required_receipts).issubset(columns)
        and {"sofa2", "sofa2_observed", "sofa2_available"}.issubset(columns)
    )


def _recompute_native_sofa1_aggregate_frame(
    frame,
    *,
    module: str,
    requested_concepts: Sequence[str],
):
    """Rebuild SOFA-1 from its consolidated organ components."""

    if not (
        module == "sofa1_score"
        and "sofa" in requested_concepts
        and set(_SOFA1_COMPONENT_NAMES).issubset(requested_concepts)
        and {"sofa", *_SOFA1_COMPONENT_NAMES}.issubset(frame.columns)
    ):
        return frame
    # The established SOFA-1 callback uses rowSums(..., na.rm=TRUE): a missing
    # organ contributes zero, including the all-missing row.
    frame["sofa"] = frame[list(_SOFA1_COMPONENT_NAMES)].sum(
        axis=1,
        skipna=True,
    ).astype("float64")
    return frame


def _recompute_native_sofa2_aggregate_frame(
    frame,
    *,
    module: str,
    requested_concepts: Sequence[str],
    database: str = "",
):
    """Rebuild a derived SOFA-2 total after row-level transformations.

    Native publication can merge several source rows into one ICU-hour key.
    Medians of a precomputed total are not generally equal to the sum of the
    independently consolidated components. The six component values and their
    owner receipts therefore remain authoritative at this boundary.
    """

    if module != "sofa2_score" or not _native_sofa2_aggregate_dependencies_present(
        requested_concepts,
        frame.columns,
    ):
        return frame

    components = list(SOFA2_COMPONENT_NAMES)
    observed = [f"{component}_observed" for component in components]
    available = [f"{component}_available" for component in components]
    component_valid = frame[components].notna().all(axis=1)
    available_frame = frame[available].astype("boolean").fillna(False)
    all_available = available_frame.all(axis=1)
    all_observed = frame[observed].astype("boolean").fillna(False).all(axis=1)
    complete = component_valid & all_available
    # Primary SOFA-2 totals use normal-value imputation for patient-level
    # missing domains.  Complete-case status remains explicit in the aggregate
    # receipts and therefore does not alter the score itself.
    frame["sofa2"] = (
        frame[components]
        .where(available_frame.to_numpy(), 0)
        .fillna(0)
        .sum(axis=1)
        .astype("float64")
    )
    structural_support = sofa2_total_structurally_supported(database)
    if not structural_support:
        frame["sofa2"] = float("nan")
        complete = pd.Series(False, index=frame.index)
    frame["sofa2_available"] = complete.astype("boolean")
    frame["sofa2_observed"] = (complete & all_observed).astype("boolean")
    return with_sofa2_missingness_flag(frame)


def _recompute_native_sofa2_aggregate_arrow(
    table,
    *,
    module: str,
    requested_concepts: Sequence[str],
    database: str = "",
):
    """Arrow-bounded counterpart of the pandas SOFA-2 aggregate rebuild."""

    if module != "sofa2_score" or not _native_sofa2_aggregate_dependencies_present(
        requested_concepts,
        table.column_names,
    ):
        return table

    import pyarrow as pa
    import pyarrow.compute as pc

    first_component, *remaining_components = SOFA2_COMPONENT_NAMES
    first_values = table[first_component]
    complete = pc.and_(
        pc.fill_null(table[f"{first_component}_available"], False),
        pc.is_valid(first_values),
    )
    all_observed = pc.fill_null(
        table[f"{first_component}_observed"], False
    )
    total = pc.if_else(
        pc.fill_null(table[f"{first_component}_available"], False),
        pc.fill_null(first_values, 0.0),
        0.0,
    )
    for component in remaining_components:
        values = table[component]
        available = pc.fill_null(table[f"{component}_available"], False)
        observed = pc.fill_null(table[f"{component}_observed"], False)
        complete = pc.and_(complete, pc.and_(available, pc.is_valid(values)))
        all_observed = pc.and_(all_observed, observed)
        total = pc.add(
            total,
            pc.if_else(available, pc.fill_null(values, 0.0), 0.0),
        )
    if not sofa2_total_structurally_supported(database):
        total = pa.nulls(len(table), type=pa.float64())
        complete = pc.and_(complete, pa.scalar(False))
    replacements = {
        "sofa2": total,
        "sofa2_observed": pc.and_(complete, all_observed),
        "sofa2_available": complete,
    }
    for name, values in replacements.items():
        index = table.column_names.index(name)
        table = table.set_column(index, table.schema.field(name), values)
    return with_sofa2_missingness_flag(table)


def _recompute_native_sofa1_aggregate_arrow(
    table,
    *,
    module: str,
    requested_concepts: Sequence[str],
):
    """Arrow-bounded counterpart of the pandas SOFA-1 aggregate rebuild."""

    if not (
        module == "sofa1_score"
        and "sofa" in requested_concepts
        and set(_SOFA1_COMPONENT_NAMES).issubset(requested_concepts)
        and {"sofa", *_SOFA1_COMPONENT_NAMES}.issubset(table.column_names)
    ):
        return table

    import pyarrow.compute as pc

    first_component, *remaining_components = _SOFA1_COMPONENT_NAMES
    total = pc.fill_null(table[first_component], 0.0)
    for component in remaining_components:
        total = pc.add(total, pc.fill_null(table[component], 0.0))
    index = table.column_names.index("sofa")
    return table.set_column(index, table.schema.field("sofa"), total)


def _recompute_native_derived_score_aggregates_frame(
    frame,
    *,
    module: str,
    requested_concepts: Sequence[str],
    database: str = "",
):
    frame = _recompute_native_sofa1_aggregate_frame(
        frame,
        module=module,
        requested_concepts=requested_concepts,
    )
    return _recompute_native_sofa2_aggregate_frame(
        frame,
        module=module,
        requested_concepts=requested_concepts,
        database=database,
    )


def _recompute_native_derived_score_aggregates_arrow(
    table,
    *,
    module: str,
    requested_concepts: Sequence[str],
    database: str = "",
):
    table = _recompute_native_sofa1_aggregate_arrow(
        table,
        module=module,
        requested_concepts=requested_concepts,
    )
    return _recompute_native_sofa2_aggregate_arrow(
        table,
        module=module,
        requested_concepts=requested_concepts,
        database=database,
    )


def _native_longitudinal_aggregation_policy(module: str) -> Dict[str, str]:
    """Describe the exact duplicate-key rule sealed into native-v2 receipts."""

    policy = {
        "boolean": "any_non_null_preserving_all_null",
        "numeric": "median_non_null_preserving_all_null",
        "owner_receipted_numeric": (
            "median_owner_available_non_null_preserving_all_unavailable"
        ),
        "string": "single_non_null_value_or_fail_on_conflict",
    }
    if module in {"sofa1_score", "sofa2_score"}:
        policy["score_component"] = "max_non_null_worst_state"
        policy["derived_score_total"] = (
            "recomputed_after_component_consolidation"
        )
    if module == "sofa2_score":
        policy["primary_missing_domain"] = (
            "normal_value_zero_when_database_domain_is_structurally_supported"
        )
        policy["aggregate_availability_receipt"] = (
            "all_six_owner_available_for_complete_case_sensitivity"
        )
    if module == PAO2_ARTERIAL_HOURLY_MIN:
        return {
            "po2": "min_at_load_time",
            "po2_specimen_status": "status_of_selected_minimum_measurement",
            "duplicate_stay_hours": "reject",
        }
    return policy


def _consolidate_native_export_row_grain(
    frame,
    *,
    module: str,
    requested_concepts: List[str],
    dictionary,
    source_charttime=None,
    database: str = "",
):
    """Enforce one deterministic physical row per native-v2 primary key.

    Demographics is a stay-level table.  A source may nevertheless expose a
    static concept at several event times; each concept is therefore selected
    independently from its nearest non-null value to ICU admission (0 h), with
    stable source order as the tie-breaker.  BMI is recomputed from the selected
    height and weight rather than copied from a potentially different row.

    Every other module has the null-equal key ``(stay_id, charttime)``. Exact
    key collisions are consolidated by the physical type family: logical any,
    numeric median, and a single non-null string value. SOFA component ordinals
    use the worst state and their totals are then re-derived. Conflicting
    strings are publication errors because silently choosing one would invent
    a category.
    """
    import numpy as np
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("native export grain consolidation requires a DataFrame")
    # Canonicalisation already owns a fresh frame.  Avoid another deep copy of
    # multi-million-row modules merely to inspect their key: this publication
    # guard must remain usable on the documented 16-GB profile.  Only normalize
    # a non-default index when an earlier time filter actually left one behind.
    working = frame
    if not isinstance(working.index, pd.RangeIndex) or (
        working.index.start != 0 or working.index.step != 1
    ):
        working = working.reset_index(drop=True)

    if module in STAY_GRAIN_SUPPORT_MODULES:
        from ..io.identity import require_unique_keys

        key = DATABASE_ID_CONFIG[database]["id_col"] if module == FIRST_IN_HOSP_FROZEN else "stay_id"
        require_unique_keys(working, [key], table=module)
        return working, {
            "row_grain": "one_row_per_icu_stay",
            "primary_key": [key],
            "null_key_equality": "not_applicable",
            "source_rows": len(working),
            "published_rows": len(working),
            "duplicate_excess_rows_after": 0,
            "rows_consolidated": 0,
        }

    if module == "demographics":
        primary_key = ["stay_id"]
        duplicate_mask = working.duplicated(primary_key, keep=False)
        duplicate_excess = int(working.duplicated(primary_key, keep="first").sum())
        duplicate_groups = int(
            working.loc[duplicate_mask, "stay_id"].nunique(dropna=False)
        )

        if source_charttime is None:
            source_time = pd.Series(np.nan, index=working.index, dtype="float64")
            source_time_present = False
            source_null_time_rows = None
        else:
            raw_time = pd.Series(source_charttime).reset_index(drop=True)
            if len(raw_time) != len(working):
                raise ValueError(
                    "demographics source charttime is not row-aligned with its frame"
                )
            source_time = pd.to_numeric(raw_time, errors="coerce")
            invalid_time = raw_time.notna() & source_time.isna()
            if bool(invalid_time.any()):
                raise ValueError(
                    "demographics source charttime must be numeric ICU-relative hours"
                )
            source_time = source_time.astype("float64")
            source_time_present = True
            source_null_time_rows = int(source_time.isna().sum())

        first_stays = working[["stay_id"]].drop_duplicates("stay_id", keep="first")
        consolidated = first_stays.reset_index(drop=True)
        conflict_groups: Dict[str, int] = {}
        for concept in _native_export_physical_value_columns(requested_concepts):
            if concept == "bmi":
                continue
            candidates = pd.DataFrame(
                {
                    "stay_id": working["stay_id"],
                    concept: working[concept],
                    "_source_time": source_time,
                    "_row_order": np.arange(len(working), dtype="int64"),
                }
            )
            non_null = candidates.loc[candidates[concept].notna()].copy()
            if non_null.empty:
                selected = pd.Series(dtype=working[concept].dtype)
                conflicts = 0
            else:
                value_counts = non_null.groupby("stay_id", sort=False, dropna=False)[
                    concept
                ].nunique(dropna=True)
                conflicts = int((value_counts > 1).sum())
                non_null["_time_missing"] = non_null["_source_time"].isna()
                non_null["_abs_source_time"] = non_null["_source_time"].abs()
                non_null = non_null.sort_values(
                    [
                        "stay_id",
                        "_time_missing",
                        "_abs_source_time",
                        "_row_order",
                    ],
                    kind="mergesort",
                )
                selected = non_null.drop_duplicates("stay_id", keep="first").set_index(
                    "stay_id"
                )[concept]
            conflict_groups[concept] = conflicts
            consolidated[concept] = consolidated["stay_id"].map(selected)

        recomputed_bmi_rows = 0
        if "bmi" in requested_concepts:
            bmi = pd.Series(np.nan, index=consolidated.index, dtype="float64")
            if {"height", "weight"}.issubset(consolidated.columns):
                height = pd.to_numeric(consolidated["height"], errors="coerce")
                weight = pd.to_numeric(consolidated["weight"], errors="coerce")
                bounds = _load_concept_bounds_map()
                height_min, height_max = bounds.get("height", (None, None))
                weight_min, weight_max = bounds.get("weight", (None, None))
                valid = height.notna() & weight.notna() & (height > 0) & (weight > 0)
                if height_min is not None:
                    valid &= height >= float(height_min)
                if height_max is not None:
                    valid &= height <= float(height_max)
                if weight_min is not None:
                    valid &= weight >= float(weight_min)
                if weight_max is not None:
                    valid &= weight <= float(weight_max)
                bmi.loc[valid] = weight.loc[valid] / (height.loc[valid] / 100.0) ** 2
                finite = np.isfinite(bmi.to_numpy(dtype="float64", na_value=np.nan))
                bmi.loc[~finite] = np.nan
                recomputed_bmi_rows = int(bmi.notna().sum())
            consolidated["bmi"] = bmi

        physical_values = _native_export_physical_value_columns(requested_concepts)
        consolidated = consolidated[["stay_id", *physical_values]].reset_index(
            drop=True
        )
        consolidated = _restore_native_export_storage_dtypes(
            consolidated,
            requested_concepts=requested_concepts,
            dictionary=dictionary,
        )
        if bool(consolidated.duplicated(primary_key, keep=False).any()):
            raise RuntimeError("demographics row-grain consolidation was not unique")
        audit: Dict[str, object] = {
            "row_grain": "one_row_per_icu_stay",
            "primary_key": primary_key,
            "null_key_equality": "not_applicable",
            "source_rows": int(len(working)),
            "published_rows": int(len(consolidated)),
            "duplicate_key_rows_before": int(duplicate_mask.sum()),
            "duplicate_key_groups_before": duplicate_groups,
            "duplicate_excess_rows_before": duplicate_excess,
            "rows_consolidated": duplicate_excess,
            "duplicate_excess_rows_after": 0,
            "source_charttime_present": source_time_present,
            "source_null_charttime_rows": source_null_time_rows,
            "static_selection_policy": (
                "nearest_non_null_value_to_icu_admission_then_source_order"
            ),
            "conflicting_non_null_stay_groups_by_concept": conflict_groups,
            "bmi_policy": "recomputed_from_selected_weight_kg_and_height_cm",
            "bounded_source_bmi_non_null_rows_discarded": (
                int(working["bmi"].notna().sum()) if "bmi" in requested_concepts else 0
            ),
            "recomputed_bmi_rows": recomputed_bmi_rows,
        }
        return consolidated, audit

    primary_key = ["stay_id", "charttime"]
    if "charttime" not in working:
        raise ValueError(
            f"native export module '{module}' has no canonical charttime column"
        )
    duplicate_mask = working.duplicated(primary_key, keep=False)
    duplicate_excess = int(working.duplicated(primary_key, keep="first").sum())
    if duplicate_excess and module == PAO2_ARTERIAL_HOURLY_MIN:
        raise ValueError("arterial PaO2 minimum contains duplicate stay-hours")
    duplicate_rows = int(duplicate_mask.sum())
    records = []
    if duplicate_rows:
        duplicate_frame = working.loc[duplicate_mask]
        for _key, group in duplicate_frame.groupby(
            primary_key,
            sort=False,
            dropna=False,
        ):
            record = {
                "stay_id": group["stay_id"].iloc[0],
                "charttime": group["charttime"].iloc[0],
                "_row_order": int(group.index.min()),
            }
            for concept in _native_export_physical_value_columns(requested_concepts, working.columns):
                kind = _native_export_storage_kind(concept, dictionary)
                values = group[concept].dropna()
                if values.empty:
                    record[concept] = pd.NA if kind in {"boolean", "string"} else np.nan
                elif kind == "boolean":
                    record[concept] = bool(values.astype("boolean").any())
                elif kind == "string":
                    distinct = values.astype("string").drop_duplicates()
                    if len(distinct) > 1:
                        key_value = (
                            int(group["stay_id"].iloc[0]),
                            group["charttime"].iloc[0],
                        )
                        raise ValueError(
                            "native export cannot consolidate conflicting string "
                            f"concept '{concept}' at key {key_value!r}: "
                            f"{distinct.astype(str).tolist()!r}"
                        )
                    record[concept] = distinct.iloc[0]
                elif concept in {*_SOFA1_COMPONENT_NAMES, *SOFA2_COMPONENT_NAMES}:
                    # Component scores already represent severity ordinals.
                    # Same-hour duplicates therefore collapse to the worst
                    # state, matching the callback's trailing-window max.
                    record[concept] = float(
                        pd.to_numeric(values, errors="raise").max()
                    )
                else:
                    record[concept] = float(
                        pd.to_numeric(values, errors="raise").median()
                    )
            records.append(record)

        unique_rows = working.loc[~duplicate_mask].copy()
        unique_rows["_row_order"] = unique_rows.index.astype("int64")
        aggregated = pd.DataFrame.from_records(records)
        consolidated = pd.concat(
            [unique_rows, aggregated], ignore_index=True, sort=False
        ).sort_values("_row_order", kind="mergesort")
        consolidated = consolidated.drop(columns="_row_order")
    else:
        consolidated = working

    consolidated = _recompute_native_derived_score_aggregates_frame(
        consolidated,
        module=module,
        requested_concepts=requested_concepts,
        database=database,
    )
    physical_values = _native_export_physical_value_columns(requested_concepts, consolidated.columns)
    consolidated = consolidated[["stay_id", "charttime", *physical_values]].reset_index(
        drop=True
    )
    consolidated = _restore_native_export_storage_dtypes(
        consolidated,
        requested_concepts=requested_concepts,
        dictionary=dictionary,
    )
    duplicate_after = int(consolidated.duplicated(primary_key, keep="first").sum())
    if duplicate_after:
        raise RuntimeError(
            f"native export module '{module}' row-grain consolidation was not unique"
        )
    audit = {
        "row_grain": "one_row_per_icu_stay_relative_hour",
        "primary_key": primary_key,
        "null_key_equality": "nulls_equal",
        "source_rows": int(len(working)),
        "published_rows": int(len(consolidated)),
        "null_charttime_rows_before": int(working["charttime"].isna().sum()),
        "null_charttime_rows_after": int(consolidated["charttime"].isna().sum()),
        "duplicate_key_rows_before": duplicate_rows,
        "duplicate_key_groups_before": int(len(records)),
        "duplicate_excess_rows_before": duplicate_excess,
        "rows_consolidated": duplicate_excess,
        "duplicate_excess_rows_after": duplicate_after,
        "aggregation_policy": _native_longitudinal_aggregation_policy(module),
    }
    return consolidated, audit


def _native_export_file_sha256(path: Path) -> str:
    """Return the content digest sealed into a native-v2 file receipt."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_NATIVE_EXPORT_ARROW_BATCH_ROWS = 262_144
_NATIVE_EXPORT_DUCKDB_MEMORY_MB = 512
_NATIVE_EXPORT_DUCKDB_CONFLICT_PARTITION_ROW_TARGET = 1_000_000
_NATIVE_EXPORT_DUCKDB_CONFLICT_PARTITION_MAX = 64
_NATIVE_EXPORT_PANDAS_FALLBACK_MAX_ROWS = 1_000_000
_NATIVE_EXPORT_PANDAS_FALLBACK_MAX_BYTES = 512 * 1024 * 1024
_NATIVE_EXPORT_PANDAS_FALLBACK_MAX_UNCOMPRESSED_BYTES = 1024 * 1024 * 1024


def _native_export_empty_schema_frame(
    *,
    module: str,
    requested_concepts: List[str],
    dictionary,
    available_columns: Sequence[str] = (),
):
    """Return the zero-row pandas representation of the native-v2 schema.

    This frame is intentionally metadata-only.  The Arrow publisher uses it to
    preserve the same pandas/Parquet logical dtypes as the legacy
    ``DataFrame.to_parquet`` path without materialising a module payload in
    pandas.
    """
    import pandas as pd

    columns = {"stay_id": pd.Series([], dtype="int64")}
    if module != "demographics" and module not in STAY_LEVEL_SUPPORT_MODULES:
        columns["charttime"] = pd.Series([], dtype="float64")
    for concept in _native_export_physical_value_columns(requested_concepts, available_columns):
        kind = _native_export_storage_kind(concept, dictionary)
        if kind == "boolean":
            columns[concept] = pd.Series([], dtype="boolean")
        elif kind == "string":
            columns[concept] = pd.Series([], dtype="string")
        elif kind == "int64":
            columns[concept] = pd.Series([], dtype="Int64")
        else:
            columns[concept] = pd.Series([], dtype="float64")
    return pd.DataFrame(columns)


def _normalise_native_export_arrow_schema(schema):
    """Normalize version-sensitive Arrow physical types in a native schema."""
    import pyarrow as pa

    fields = [
        pa.field(
            field.name,
            pa.string() if pa.types.is_large_string(field.type) else field.type,
            nullable=field.nullable,
            metadata=field.metadata,
        )
        for field in schema
    ]
    return pa.schema(fields, metadata=schema.metadata)


def _native_export_arrow_schema(schema_frame):
    """Return one stable Arrow schema across pandas string backends.

    pandas 3 may expose ``StringDtype`` to Arrow as ``large_string`` while
    earlier supported combinations expose the same logical column as
    ``string``.  Native-v2 manifests are reproducibility receipts, so their
    physical schema must not depend on the runner's pandas version.
    """
    import pyarrow as pa

    inferred = pa.Table.from_pandas(schema_frame, preserve_index=False).schema
    return _normalise_native_export_arrow_schema(inferred)


def _load_eicu_tidal_volume_age_lookup(output_root: Path) -> pd.Series:
    """Load the canonical eICU age evidence used by the publication gate."""

    import pyarrow.parquet as pq

    path = output_root / "demographics.parquet"
    if not path.is_file() or path.is_symlink():
        raise ValueError(
            "eICU ventilator publication requires demographics.parquet for "
            "age-aware tidal-volume validation"
        )
    names = set(pq.read_schema(path).names)
    identity = next(
        (column for column in ("stay_id", "patientunitstayid") if column in names),
        None,
    )
    if identity is None or "age" not in names:
        raise ValueError(
            "eICU demographics lacks stay identity or age for tidal-volume "
            "publication validation"
        )
    demographics = pd.read_parquet(path, columns=[identity, "age"])
    demographics = demographics.dropna(subset=[identity]).drop_duplicates(
        subset=[identity], keep="first"
    )
    return pd.Series(
        pd.to_numeric(demographics["age"], errors="coerce").to_numpy(),
        index=pd.to_numeric(demographics[identity], errors="coerce"),
        dtype="float64",
    )


def _enforce_eicu_tidal_volume_publication_semantics(
    frame,
    *,
    database: str,
    module: str,
    age_lookup: Optional[pd.Series],
) -> Dict[str, Dict[str, object]]:
    """Fail closed on implausibly small canonical eICU tidal volumes.

    eICU's respiratoryCharting source mixes L- and mL-scale values, while its
    separate ``lab.TV`` channel is nominally mL but has a sparse low-value
    tail.  Source callbacks resolve the raw-source semantics.  This final
    native-v2 guard prevents an adult or unknown-age value below 50 mL from
    surviving a later multi-source merge.  Known paediatric measured values
    remain valid.  Set tidal volume additionally rejects all positive values
    at or below 2 mL, matching the sealed-release unit gate.
    """

    if database != "eicu" or module != "ventilator":
        return {}
    if age_lookup is None:
        raise ValueError("eICU tidal-volume publication age lookup is missing")
    if "stay_id" not in frame.columns:
        raise ValueError("eICU ventilator publication lacks canonical stay_id")

    ages = pd.to_numeric(frame["stay_id"].map(age_lookup), errors="coerce")
    adult_or_unknown = ages.ge(18) | ages.isna()
    audit: Dict[str, Dict[str, object]] = {}
    for concept in ("tidal_vol", "tidal_vol_set"):
        if concept not in frame.columns:
            continue
        values = pd.to_numeric(frame[concept], errors="coerce")
        positive_small = values.gt(0) & values.lt(50)
        invalid = positive_small & adult_or_unknown
        if concept == "tidal_vol_set":
            invalid |= values.gt(0) & values.le(2)
        invalid_count = int(invalid.sum())
        if invalid_count:
            frame.loc[invalid, concept] = float("nan")
        audit[concept] = {
            "policy": (
                "known-paediatric measured values may be below 50 mL; "
                "adult/unknown-age values below 50 mL are quarantined; "
                "set values at or below 2 mL are always quarantined"
            ),
            "excluded_semantically_invalid": invalid_count,
            "adult_or_unknown_small_rows": int(
                (positive_small & adult_or_unknown).sum()
            ),
            "all_age_set_le_2_rows": int(
                ((values.gt(0) & values.le(2)).sum())
                if concept == "tidal_vol_set"
                else 0
            ),
        }
    return audit


def _native_export_arrow_batch_rows() -> int:
    """Resolve a bounded publisher batch without exposing an unbounded knob."""
    raw = os.environ.get("EASYICU_NATIVE_PUBLISH_BATCH_ROWS")
    if raw is None:
        return _NATIVE_EXPORT_ARROW_BATCH_ROWS
    try:
        requested = int(raw)
    except (TypeError, ValueError):
        return _NATIVE_EXPORT_ARROW_BATCH_ROWS
    return min(1_000_000, max(16_384, requested))


def _native_export_duckdb_memory_mb() -> int:
    """Resolve the spillable uniqueness-audit memory ceiling."""
    raw = os.environ.get("EASYICU_NATIVE_PUBLISH_DUCKDB_MEMORY_MB")
    if raw is None:
        return _NATIVE_EXPORT_DUCKDB_MEMORY_MB
    try:
        requested = int(raw)
    except (TypeError, ValueError):
        return _NATIVE_EXPORT_DUCKDB_MEMORY_MB
    return min(1_024, max(128, requested))


def _native_export_pandas_fallback_size(path: Path) -> Dict[str, int]:
    """Return physical bounds used before any full-frame fallback."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    metadata = parquet.metadata
    return {
        "rows": int(metadata.num_rows),
        "parquet_bytes": int(path.stat().st_size),
        "uncompressed_parquet_bytes": int(
            sum(
                metadata.row_group(index).total_byte_size
                for index in range(metadata.num_row_groups)
            )
        ),
    }


def _native_export_pandas_fallback_is_bounded(size: Dict[str, int]) -> bool:
    return (
        size["rows"] <= _NATIVE_EXPORT_PANDAS_FALLBACK_MAX_ROWS
        and size["parquet_bytes"] <= _NATIVE_EXPORT_PANDAS_FALLBACK_MAX_BYTES
        and size["uncompressed_parquet_bytes"]
        <= _NATIVE_EXPORT_PANDAS_FALLBACK_MAX_UNCOMPRESSED_BYTES
    )


def _native_export_arrow_row_grain_audit(
    path: Path,
    *,
    module: str,
) -> Dict[str, object]:
    """Audit a canonical temporary Parquet with bounded, spillable DuckDB.

    Hashing all keys in Python would itself recreate a multi-gigabyte working
    set. DuckDB has an explicit memory ceiling and private spill storage
    managed by the runtime owner for its global NULL-equal uniqueness proof.
    """

    if module == "demographics":
        raise ValueError("Arrow row-grain audit is longitudinal-only")
    memory_mb = _native_export_duckdb_memory_mb()
    with duckdb_spill.connection(
        database=':memory:',
        config={
            'memory_limit': f'{memory_mb}MB',
            'threads': '1',
        },
    ) as connection:
        row = connection.execute(
            """
            WITH key_counts AS (
                SELECT stay_id, charttime, count(*)::BIGINT AS n
                FROM read_parquet(?)
                GROUP BY stay_id, charttime
            )
            SELECT
                coalesce(sum(n), 0)::BIGINT AS source_rows,
                coalesce(sum(n) FILTER (WHERE charttime IS NULL), 0)::BIGINT
                    AS null_charttime_rows,
                coalesce(sum(n) FILTER (WHERE n > 1), 0)::BIGINT
                    AS duplicate_key_rows,
                count(*) FILTER (WHERE n > 1)::BIGINT
                    AS duplicate_key_groups,
                coalesce(sum(n - 1) FILTER (WHERE n > 1), 0)::BIGINT
                    AS duplicate_excess_rows
            FROM key_counts
            """,
            [str(path)],
        ).fetchone()
    if row is None:
        raise RuntimeError("native export DuckDB row-grain audit returned no result")
    source_rows, null_rows, duplicate_rows, duplicate_groups, duplicate_excess = (
        int(value) for value in row
    )
    if duplicate_excess and module == PAO2_ARTERIAL_HOURLY_MIN:
        raise ValueError("arterial PaO2 minimum contains duplicate stay-hours")
    return {
        "row_grain": "one_row_per_icu_stay_relative_hour",
        "primary_key": ["stay_id", "charttime"],
        "null_key_equality": "nulls_equal",
        "source_rows": source_rows,
        "published_rows": source_rows,
        "null_charttime_rows_before": null_rows,
        "null_charttime_rows_after": null_rows,
        "duplicate_key_rows_before": duplicate_rows,
        "duplicate_key_groups_before": duplicate_groups,
        "duplicate_excess_rows_before": duplicate_excess,
        "rows_consolidated": 0,
        "duplicate_excess_rows_after": duplicate_excess,
        "aggregation_policy": _native_longitudinal_aggregation_policy(module),
        "publication_backend": "pyarrow_record_batches",
        "uniqueness_backend": "duckdb_bounded_spillable_hash_aggregate",
        "uniqueness_memory_limit_mb": memory_mb,
    }


def _native_export_duckdb_consolidate_row_grain(
    path: Path,
    *,
    module: str,
    requested_concepts: List[str],
    dictionary,
    before_audit: Dict[str, object],
    database: str = "",
) -> tuple[Dict[str, object], Dict[str, int]]:
    """Consolidate a large duplicate-bearing longitudinal parquet boundedly.

    Only the old fallback needed a full pandas DataFrame.  DuckDB can perform
    the same NULL-equal key grouping under the publisher's fixed memory limit
    and spill beside the output.  A final bounded Arrow pass restores the
    package's canonical schema metadata without materialising the module.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    if module == "demographics":
        raise ValueError("DuckDB row-grain consolidation is longitudinal-only")

    def quote_identifier(value: str) -> str:
        return '"' + str(value).replace('"', '""') + '"'

    memory_mb = _native_export_duckdb_memory_mb()
    target_schema = pq.read_schema(path)
    duckdb_output = path.with_name(f".{module}.native-v2.duckdb.tmp.parquet")
    arrow_output = path.with_name(f".{module}.native-v2.arrow.tmp.parquet")
    for candidate in (duckdb_output, arrow_output):
        if candidate.exists() or candidate.is_symlink():
            raise ValueError(
                f"native_export_v2 refuses stale consolidation file: {candidate}"
            )

    physical_values = _native_export_physical_value_columns(requested_concepts, target_schema.names)
    string_concepts = [
        concept
        for concept in physical_values
        if _native_export_storage_kind(concept, dictionary) == "string"
    ]
    duplicate_key_rows = int(before_audit["duplicate_key_rows_before"])
    conflict_partition_count = min(
        _NATIVE_EXPORT_DUCKDB_CONFLICT_PARTITION_MAX,
        max(
            1,
            (
                duplicate_key_rows
                + _NATIVE_EXPORT_DUCKDB_CONFLICT_PARTITION_ROW_TARGET
                - 1
            )
            // _NATIVE_EXPORT_DUCKDB_CONFLICT_PARTITION_ROW_TARGET,
        ),
    )
    aggregate_expressions = []
    for concept in physical_values:
        column = quote_identifier(concept)
        alias = quote_identifier(concept)
        kind = _native_export_storage_kind(concept, dictionary)
        if kind == "boolean":
            expression = f"bool_or({column})::BOOLEAN AS {alias}"
        elif kind == "string":
            expression = (
                f"first({column} ORDER BY _row_order) "
                f"FILTER (WHERE {column} IS NOT NULL)::VARCHAR AS {alias}"
            )
        elif concept in SOFA2_COMPONENT_NAMES:
            expression = f"max({column})::DOUBLE AS {alias}"
        elif concept in _SOFA1_COMPONENT_NAMES:
            expression = f"max({column})::DOUBLE AS {alias}"
        elif concept in requested_concepts and concept.startswith("sofa2"):
            expression = f"median({column})::DOUBLE AS {alias}"
        else:
            expression = f"median({column})::DOUBLE AS {alias}"
        aggregate_expressions.append(expression)

    source_columns = ", ".join(
        quote_identifier(column)
        for column in ("stay_id", "charttime", *physical_values)
    )
    output_columns = ", ".join(
        quote_identifier(column)
        for column in ("stay_id", "charttime", *physical_values)
    )
    aggregate_sql = ",\n                        ".join(aggregate_expressions)

    try:
        with duckdb_spill.connection(
            database=':memory:',
            config={
                'memory_limit': f'{memory_mb}MB',
                'threads': '1',
                'preserve_insertion_order': 'true',
            },
        ) as connection:
            if string_concepts:
                conflict_counts = ", ".join(
                    f"count(DISTINCT s.{quote_identifier(concept)}) "
                    f"AS {quote_identifier('_conflict_' + concept)}"
                    for concept in string_concepts
                )
                conflict_predicate = " OR ".join(
                    f"{quote_identifier('_conflict_' + concept)} > 1"
                    for concept in string_concepts
                )
                conflict_row = None
                for conflict_partition in range(conflict_partition_count):
                    conflict_row = connection.execute(
                        f"""
                        WITH conflicts AS (
                            SELECT
                                s.stay_id,
                                s.charttime,
                                count(*)::BIGINT AS _key_rows,
                                {conflict_counts}
                            FROM read_parquet(?) AS s
                            WHERE hash(s.stay_id, s.charttime) % ? = ?
                            GROUP BY s.stay_id, s.charttime
                        )
                        SELECT * EXCLUDE (_key_rows)
                        FROM conflicts
                        WHERE _key_rows > 1
                          AND ({conflict_predicate})
                        LIMIT 1
                        """,
                        [
                            str(path),
                            conflict_partition_count,
                            conflict_partition,
                        ],
                    ).fetchone()
                    if conflict_row is not None:
                        break
                if conflict_row is not None:
                    stay_id, charttime, *counts = conflict_row
                    conflict_index = next(
                        index for index, count in enumerate(counts) if count > 1
                    )
                    concept = string_concepts[conflict_index]
                    values = connection.execute(
                        f"""
                        SELECT DISTINCT {quote_identifier(concept)}
                        FROM read_parquet(?)
                        WHERE stay_id IS NOT DISTINCT FROM ?
                          AND charttime IS NOT DISTINCT FROM ?
                          AND {quote_identifier(concept)} IS NOT NULL
                        ORDER BY {quote_identifier(concept)}
                        """,
                        [str(path), stay_id, charttime],
                    ).fetchall()
                    raise ValueError(
                        "native export cannot consolidate conflicting string "
                        f"concept {concept!r} at key {(stay_id, charttime)!r}: "
                        f"{[value[0] for value in values]!r}"
                    )

            connection.execute(
                f"""
                COPY (
                    WITH source AS (
                        SELECT
                            file_row_number::BIGINT AS _row_order,
                            {source_columns}
                        FROM read_parquet(?, file_row_number=true)
                    ), consolidated AS (
                        SELECT
                            min(_row_order)::BIGINT AS _row_order,
                            stay_id::BIGINT AS stay_id,
                            charttime::DOUBLE AS charttime,
                            {aggregate_sql}
                        FROM source
                        GROUP BY stay_id, charttime
                    )
                    SELECT {output_columns}
                    FROM consolidated
                    ORDER BY _row_order
                ) TO ? (
                    FORMAT PARQUET,
                    COMPRESSION SNAPPY,
                    ROW_GROUP_SIZE 262144
                )
                """,
                # DuckDB binds COPY's TO placeholder before placeholders
                # in its SELECT body, irrespective of textual order.
                [str(duckdb_output), str(path)],
            )

        # DuckDB deliberately owns the global grouping; Arrow owns the exact
        # package schema and pandas metadata.  This pass is record-batch bounded.
        source_file = pq.ParquetFile(duckdb_output)
        concept_non_null = {concept: 0 for concept in requested_concepts}
        writer = pq.ParquetWriter(arrow_output, target_schema, compression="snappy")
        try:
            for batch in source_file.iter_batches(
                batch_size=_native_export_arrow_batch_rows(),
                use_threads=False,
            ):
                table = pa.Table.from_batches([batch]).cast(target_schema, safe=True)
                table = _recompute_native_derived_score_aggregates_arrow(
                    table,
                    module=module,
                    requested_concepts=requested_concepts,
                    database=database,
                )
                for concept in requested_concepts:
                    column = table[concept]
                    concept_non_null[concept] += int(len(column) - column.null_count)
                if len(table):
                    writer.write_table(table)
                del table
                _release_stream_batch_memory(pa, trim_native_allocator=False)
        finally:
            writer.close()
        arrow_output.replace(path)
    except Exception:
        arrow_output.unlink(missing_ok=True)
        raise
    finally:
        duckdb_output.unlink(missing_ok=True)

    after_audit = _native_export_arrow_row_grain_audit(path, module=module)
    if int(after_audit["duplicate_excess_rows_after"]):
        raise RuntimeError(
            f"native export module {module!r} DuckDB consolidation was not unique"
        )
    expected_rows = int(before_audit["source_rows"]) - int(
        before_audit["duplicate_excess_rows_before"]
    )
    if int(after_audit["published_rows"]) != expected_rows:
        raise RuntimeError(
            f"native export module {module!r} DuckDB consolidation changed the "
            f"row count unexpectedly ({after_audit['published_rows']} != "
            f"{expected_rows})"
        )

    after_audit.update(
        {
            "source_rows": int(before_audit["source_rows"]),
            "null_charttime_rows_before": int(
                before_audit["null_charttime_rows_before"]
            ),
            "duplicate_key_rows_before": int(before_audit["duplicate_key_rows_before"]),
            "duplicate_key_groups_before": int(
                before_audit["duplicate_key_groups_before"]
            ),
            "duplicate_excess_rows_before": int(
                before_audit["duplicate_excess_rows_before"]
            ),
            "rows_consolidated": int(before_audit["duplicate_excess_rows_before"]),
            "publication_backend": ("duckdb_bounded_spillable_row_grain_consolidation"),
            "consolidation_memory_limit_mb": memory_mb,
            "string_conflict_audit_partitions": conflict_partition_count,
        }
    )
    return after_audit, concept_non_null


_NATIVE_EXPORT_CANONICAL_ROW_GROUP = 262_144


def _canonicalise_native_export_row_order(path: Path, *, module: str) -> None:
    """Rewrite a module file in an order that no execution profile can change.

    Streamed extraction interleaves patients across batches and appends each
    batch, so the row order followed the batch size and with it the memory
    budget: a 14 GB laptop and a server wrote different bytes for equal
    values. Rows are sorted by ``stay_id``, ``charttime`` and then every other
    column, nulls last, so only fully identical rows can tie. A
    computation-order -0.0 is written as +0.0. The schema, its metadata and
    the row-group size are fixed; DuckDB sorts out of core within the
    publication memory ceiling.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    path = Path(path)
    target_schema = pq.read_schema(path)
    names = list(target_schema.names)
    keys = [name for name in ("stay_id", "charttime") if name in names]
    order = [
        name
        for name in [*keys, *(name for name in names if name not in keys)]
        if not pa.types.is_nested(target_schema.field(name).type)
    ]
    duckdb_output = path.with_name(f".{module}.native-v2-order.duckdb.tmp.parquet")
    arrow_output = path.with_name(f".{module}.native-v2-order.arrow.tmp.parquet")
    for candidate in (duckdb_output, arrow_output):
        if candidate.exists() or candidate.is_symlink():
            raise ValueError(
                f"native_export_v2 refuses stale row-order file: {candidate}"
            )

    def quote_identifier(value: str) -> str:
        return '"' + str(value).replace('"', '""') + '"'

    order_sql = ", ".join(f"{quote_identifier(name)} ASC NULLS LAST" for name in order)
    try:
        threads = max(1, min(4, int(os.environ.get("EASYICU_DUCKDB_THREADS", "1"))))
    except ValueError:
        threads = 1
    float_columns = [
        index
        for index, field in enumerate(target_schema)
        if pa.types.is_floating(field.type)
    ]

    def canonical(table):
        table = table.select(names).cast(target_schema)
        for index in float_columns:
            field = target_schema.field(index)
            table = table.set_column(
                index, field, pc.add(table.column(index), pa.scalar(0.0, field.type))
            )
        return table

    try:
        with duckdb_spill.connection(
            database=":memory:",
            config={
                "memory_limit": f"{_native_export_duckdb_memory_mb()}MB",
                "threads": str(threads),
            },
        ) as connection:
            connection.execute(
                f"""
                COPY (
                    SELECT * FROM read_parquet(?)
                    {"ORDER BY " + order_sql if order_sql else ""}
                ) TO ? (FORMAT PARQUET, COMPRESSION SNAPPY)
                """,
                # DuckDB binds COPY's destination before the query input.
                [str(duckdb_output), str(path)],
            )
        writer = pq.ParquetWriter(arrow_output, target_schema, compression="snappy")
        try:
            pending = []
            pending_rows = 0
            for batch in pq.ParquetFile(duckdb_output).iter_batches(batch_size=65_536):
                pending.append(canonical(pa.Table.from_batches([batch])))
                pending_rows += batch.num_rows
                while pending_rows >= _NATIVE_EXPORT_CANONICAL_ROW_GROUP:
                    table = pa.concat_tables(pending)
                    writer.write_table(
                        table.slice(0, _NATIVE_EXPORT_CANONICAL_ROW_GROUP),
                        row_group_size=_NATIVE_EXPORT_CANONICAL_ROW_GROUP,
                    )
                    rest = table.slice(_NATIVE_EXPORT_CANONICAL_ROW_GROUP)
                    pending, pending_rows = [rest], rest.num_rows
            if pending_rows:
                writer.write_table(
                    pa.concat_tables(pending),
                    row_group_size=_NATIVE_EXPORT_CANONICAL_ROW_GROUP,
                )
        finally:
            writer.close()
        os.replace(arrow_output, path)
    finally:
        duckdb_output.unlink(missing_ok=True)
        arrow_output.unlink(missing_ok=True)


def _enforce_native_export_supp_o2_support(
    path: Path,
    *,
    module: str,
) -> Optional[Dict[str, int | str]]:
    """Remove supplemental-oxygen claims orphaned by canonical time filtering.

    ``supp_o2`` is derived before native-v2 applies its ICU-episode time-axis
    guard. A ventilation point just beyond ``LOS + 24 h`` can therefore be
    removed while its hour-bucketed ``supp_o2`` row remains inside the allowed
    interval. Re-evaluate support against the canonical file so every true
    claim is backed by FiO2 > 21% or a device oxygen flow > 0 L/min at that
    key, or by a true ventilation indicator in the corresponding one-hour
    bucket.

    The global support join is spillable and bounded. Rows made completely
    empty by clearing an orphan are removed as well; native-v2 must not publish
    a key with no physical concept evidence.
    """
    if module != "respiratory":
        return None


    import pyarrow as pa
    import pyarrow.parquet as pq

    target_schema = pq.read_schema(path)
    names = list(target_schema.names)
    required = {"stay_id", "charttime", "fio2", "o2_flow", "supp_o2", "vent_ind"}
    if "supp_o2" not in names:
        return None
    missing_support_columns = required - set(names)
    if missing_support_columns:
        raise ValueError(
            "native respiratory publication cannot validate supp_o2 without "
            f"its support columns: {sorted(missing_support_columns)}"
        )

    def quote_identifier(value: str) -> str:
        return '"' + str(value).replace('"', '""') + '"'

    memory_mb = _native_export_duckdb_memory_mb()
    duckdb_output = path.with_name(
        f".{module}.native-v2-supp-support.duckdb.tmp.parquet"
    )
    arrow_output = path.with_name(
        f".{module}.native-v2-supp-support.arrow.tmp.parquet"
    )
    for candidate in (duckdb_output, arrow_output):
        if candidate.exists() or candidate.is_symlink():
            raise ValueError(
                "native_export_v2 refuses stale supplemental-oxygen support "
                f"file: {candidate}"
            )

    value_columns = [
        name for name in names if name not in {"stay_id", "charttime"}
    ]
    other_value_columns = [name for name in value_columns if name != "supp_o2"]
    other_value_predicate = " OR ".join(
        f"s.{quote_identifier(name)} IS NOT NULL" for name in other_value_columns
    )
    if not other_value_predicate:  # pragma: no cover - required columns prevent it
        other_value_predicate = "FALSE"
    output_columns = ",\n                            ".join(
        (
            "CASE WHEN _orphan_supp_o2 THEN NULL::BOOLEAN "
            f"ELSE s.{quote_identifier(name)} END AS {quote_identifier(name)}"
            if name == "supp_o2"
            else f"s.{quote_identifier(name)}"
        )
        for name in names
    )

    try:
        with duckdb_spill.connection(
            database=':memory:',
            config={
                'memory_limit': f'{memory_mb}MB',
                'threads': '1',
                'preserve_insertion_order': 'true',
            },
        ) as connection:
            support_ctes = """
                WITH source AS (
                    SELECT file_row_number::BIGINT AS _row_order, *
                    FROM read_parquet(?, file_row_number=true)
                ), vent_support AS (
                    SELECT DISTINCT
                        stay_id,
                        floor(charttime)::DOUBLE AS charttime,
                        TRUE AS _vent_support
                    FROM source
                    WHERE vent_ind IS TRUE AND charttime IS NOT NULL
                ), marked AS (
                    SELECT
                        s.*,
                        (
                            s.supp_o2 IS TRUE
                            AND NOT (
                                coalesce(s.fio2 > 21.0, FALSE)
                                OR coalesce(s.o2_flow > 0.0, FALSE)
                                OR coalesce(v._vent_support, FALSE)
                            )
                        ) AS _orphan_supp_o2,
                        (""" + other_value_predicate + """) AS _has_other_value
                    FROM source AS s
                    LEFT JOIN vent_support AS v
                      ON s.stay_id IS NOT DISTINCT FROM v.stay_id
                     AND floor(s.charttime) IS NOT DISTINCT FROM v.charttime
                )
            """
            before = connection.execute(
                support_ctes
                + """
                SELECT
                    count(*)::BIGINT,
                    count(*) FILTER (WHERE _orphan_supp_o2)::BIGINT,
                    count(*) FILTER (
                        WHERE _orphan_supp_o2 AND NOT _has_other_value
                    )::BIGINT,
                    count(*) FILTER (
                        WHERE _orphan_supp_o2
                          AND NOT _has_other_value
                          AND charttime IS NULL
                    )::BIGINT
                FROM marked
                """,
                [str(path)],
            ).fetchone()
            if before is None:  # pragma: no cover - aggregate always returns
                raise RuntimeError(
                    "native supplemental-oxygen support audit returned no row"
                )
            rows_before, orphan_claims, empty_rows, empty_null_time_rows = (
                int(value) for value in before
            )
            if orphan_claims:
                connection.execute(
                    f"""
                    COPY (
                        {support_ctes}
                        SELECT
                            {output_columns}
                        FROM marked AS s
                        WHERE NOT (
                            _orphan_supp_o2 AND NOT _has_other_value
                        )
                        ORDER BY _row_order
                    ) TO ? (
                        FORMAT PARQUET,
                        COMPRESSION SNAPPY,
                        ROW_GROUP_SIZE 262144
                    )
                    """,
                    # DuckDB binds COPY's destination before the CTE input.
                    [str(duckdb_output), str(path)],
                )

        if orphan_claims:
            source_file = pq.ParquetFile(duckdb_output)
            writer = pq.ParquetWriter(
                arrow_output, target_schema, compression="snappy"
            )
            rows_after = 0
            try:
                for batch in source_file.iter_batches(
                    batch_size=_native_export_arrow_batch_rows(),
                    use_threads=False,
                ):
                    table = pa.Table.from_batches([batch]).cast(
                        target_schema, safe=True
                    )
                    rows_after += len(table)
                    if len(table):
                        writer.write_table(table)
                    del table
                    _release_stream_batch_memory(pa, trim_native_allocator=False)
            finally:
                writer.close()
            expected_rows = rows_before - empty_rows
            if rows_after != expected_rows:
                raise RuntimeError(
                    "native supplemental-oxygen support repair changed the row "
                    f"count unexpectedly ({rows_after} != {expected_rows})"
                )
            arrow_output.replace(path)
        else:
            rows_after = rows_before
    except Exception:
        arrow_output.unlink(missing_ok=True)
        raise
    finally:
        duckdb_output.unlink(missing_ok=True)

    return {
        "policy": (
            "true_supp_o2_requires_canonical_fio2_gt_21_or_o2_flow_gt_0_or_"
            "hour_bucketed_canonical_vent_ind"
        ),
        "ventilation_time_projection": "floor_to_one_hour",
        "excluded_semantically_invalid": orphan_claims,
        "empty_rows_removed": empty_rows,
        "empty_null_charttime_rows_removed": empty_null_time_rows,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "duckdb_memory_limit_mb": memory_mb,
    }


def _try_publish_native_export_arrow_fast_path(
    *,
    source_parquet: Path,
    temporary_parquet: Path,
    module: str,
    requested_concepts: List[str],
    dictionary,
    stay_time_upper_bounds: Dict[int, float],
    database: str,
    eicu_tidal_volume_age_lookup: Optional[pd.Series],
) -> Optional[Dict[str, object]]:
    """Publish a unique longitudinal module without a full pandas payload.

    The temporary file is canonicalised and bounded batch-by-batch.  A global
    NULL-equal uniqueness audit is then performed under a fixed DuckDB memory
    budget. Small duplicate-bearing modules return ``None`` for the exact
    pandas consolidation path. Large modules use the same aggregation contract
    in a bounded, spillable DuckDB query.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if module == "demographics" or module in STAY_GRAIN_SUPPORT_MODULES:
        return None
    source_file = pq.ParquetFile(source_parquet)
    if source_file.metadata.num_rows == 0:
        return None
    source_schema = source_file.schema_arrow
    if module == "sofa1_score":
        _require_sofa1_time_basis(source_schema)
    if len(set(source_schema.names)) != len(source_schema.names):
        raise ValueError("native export frame has duplicate physical columns")
    candidates = [
        column for column in _NATIVE_EXPORT_ID_COLUMNS if column in source_schema.names
    ]
    if not candidates:
        raise ValueError("native export frame has no ICU-stay identity column")
    identity = "stay_id" if "stay_id" in candidates else candidates[0]
    schema_frame = _native_export_empty_schema_frame(
        module=module,
        requested_concepts=requested_concepts,
        dictionary=dictionary,
        available_columns=source_schema.names,
    )
    target_schema = _native_export_arrow_schema(schema_frame)
    if module == "sofa1_score":
        target_schema = target_schema.with_metadata({
            **(target_schema.metadata or {}),
            _SOFA1_TIME_BASIS_KEY: _SOFA1_TIME_BASIS,
        })
    read_columns = list(
        dict.fromkeys(
            [
                identity,
                *(("charttime",) if "charttime" in source_schema.names else ()),
                *(
                    concept
                    for concept in _native_export_physical_value_columns(
                        requested_concepts, source_schema.names,
                    )
                    if concept in source_schema.names
                ),
            ]
        )
    )
    time_axis_audit: Optional[Dict[str, object]] = None
    bounds_audit: Optional[Dict[str, Dict[str, object]]] = None
    semantic_audit: Optional[Dict[str, Dict[str, object]]] = None
    concept_non_null = {concept: 0 for concept in requested_concepts}
    writer = None
    try:
        writer = pq.ParquetWriter(
            temporary_parquet,
            target_schema,
            compression="snappy",
        )
        for batch in source_file.iter_batches(
            batch_size=_native_export_arrow_batch_rows(),
            columns=read_columns,
            use_threads=False,
        ):
            # Reuse the established validators on one bounded record batch.
            # This is deliberately a small pandas bridge, never a full-module
            # DataFrame; it minimizes semantic drift across pandas/Arrow types.
            frame = batch.to_pandas()
            frame = _canonicalise_native_export_frame(
                frame,
                module=module,
                requested_concepts=requested_concepts,
                dictionary=dictionary,
                database=database,
            )
            batch_semantic_audit = _enforce_eicu_tidal_volume_publication_semantics(
                frame,
                database=database,
                module=module,
                age_lookup=eicu_tidal_volume_age_lookup,
            )
            frame, batch_time_audit = _enforce_native_export_time_axis(
                frame,
                module=module,
                stay_time_upper_bounds=stay_time_upper_bounds,
                database=database,
            )
            batch_bounds_audit = _enforce_native_export_concept_bounds(
                frame,
                requested_concepts=requested_concepts,
                dictionary=dictionary,
                database=database,
            )
            if time_axis_audit is None:
                time_axis_audit = dict(batch_time_audit)
            else:
                for field in (
                    "excluded_rows",
                    "excluded_untimed_empty_rows",
                    "excluded_untimed_negative_rrt_criteria_rows",
                    "normalized_stay_level_rows",
                    "rows_with_los_bound",
                    "event_rows",
                    "timed_event_rows",
                    "event_time_missing_rows",
                    "event_time_without_event_rows",
                    "negative_event_time_rows",
                ):
                    if field in batch_time_audit:
                        time_axis_audit[field] = int(
                            time_axis_audit.get(field, 0)
                        ) + int(batch_time_audit[field])
            if bounds_audit is None:
                bounds_audit = {
                    concept: dict(record)
                    for concept, record in batch_bounds_audit.items()
                }
            else:
                for concept, record in batch_bounds_audit.items():
                    for field in ("excluded_out_of_bounds", "stays_all_out_of_bounds"):
                        bounds_audit[concept][field] = int(
                            bounds_audit[concept].get(field, 0)
                        ) + int(record.get(field, 0))
            if semantic_audit is None:
                semantic_audit = {
                    concept: dict(record)
                    for concept, record in batch_semantic_audit.items()
                }
            else:
                for concept, record in batch_semantic_audit.items():
                    if concept not in semantic_audit:
                        semantic_audit[concept] = dict(record)
                        continue
                    current = semantic_audit[concept]
                    for field in (
                        "excluded_semantically_invalid",
                        "adult_or_unknown_small_rows",
                        "all_age_set_le_2_rows",
                    ):
                        current[field] = int(current.get(field, 0)) + int(
                            record.get(field, 0)
                        )
            for concept in requested_concepts:
                concept_non_null[concept] += int(frame[concept].notna().sum())
            output = pa.Table.from_pandas(
                frame,
                schema=target_schema,
                preserve_index=False,
                safe=True,
            )
            if len(output):
                writer.write_table(output)
            del output, frame
            _release_stream_batch_memory(
                pa,
                trim_native_allocator=False,
            )
        writer.close()
        writer = None
    except Exception:
        if writer is not None:
            writer.close()
        temporary_parquet.unlink(missing_ok=True)
        raise

    if time_axis_audit is None or bounds_audit is None:
        temporary_parquet.unlink(missing_ok=True)
        raise RuntimeError("native export Arrow publisher observed no source batches")

    row_grain_audit = _native_export_arrow_row_grain_audit(
        temporary_parquet,
        module=module,
    )
    duplicate_excess = int(row_grain_audit["duplicate_excess_rows_before"])
    if duplicate_excess:
        fallback_size = _native_export_pandas_fallback_size(source_parquet)
        if _native_export_pandas_fallback_is_bounded(fallback_size):
            temporary_parquet.unlink(missing_ok=True)
            return None
        row_grain_audit, concept_non_null = _native_export_duckdb_consolidate_row_grain(
            temporary_parquet,
            module=module,
            requested_concepts=requested_concepts,
            dictionary=dictionary,
            before_audit=row_grain_audit,
            database=database,
        )

    return {
        "schema_frame": schema_frame,
        "rows": int(row_grain_audit["published_rows"]),
        "time_axis_audit": time_axis_audit,
        "bounds_audit": bounds_audit,
        "semantic_audit": semantic_audit or {},
        "row_grain_audit": row_grain_audit,
        "concept_non_null": concept_non_null,
    }


def _native_export_stay_time_upper_bounds(outcome_frame) -> Dict[int, float]:
    """Return each stay's last plausible ICU-relative event hour.

    ``los_icu`` is a cross-database days concept.  A one-day post-discharge
    allowance preserves boundary measurements while preventing a single
    corrupt source timestamp from stretching hourly score grids for years.
    """
    import pandas as pd
    from ..utils.time_units import ICU_TIME_POST_DISCHARGE_HOURS

    if not isinstance(outcome_frame, pd.DataFrame) or "los_icu" not in outcome_frame:
        return {}
    identity = next(
        (
            column
            for column in _NATIVE_EXPORT_ID_COLUMNS
            if column in outcome_frame.columns
        ),
        None,
    )
    if identity is None:
        return {}
    stay_id = pd.to_numeric(outcome_frame[identity], errors="coerce")
    los_days = pd.to_numeric(outcome_frame["los_icu"], errors="coerce")
    valid = stay_id.notna() & los_days.notna() & (los_days >= 0)
    if not bool(valid.any()):
        return {}
    bounds = pd.DataFrame(
        {
            "stay_id": stay_id.loc[valid].astype("int64"),
            "upper": (
                los_days.loc[valid].astype("float64") * 24.0
                + ICU_TIME_POST_DISCHARGE_HOURS
            ),
        }
    )
    return {
        int(key): float(value)
        for key, value in bounds.groupby("stay_id", sort=False)["upper"].max().items()
    }


def _native_export_time_window_authority(
    *,
    modules: Sequence[str],
    stay_time_upper_bounds: Mapping[int, float] | int,
    required: bool,
) -> Dict[str, object]:
    """Describe the shared publication policy, refusing an unbounded claim."""
    static_modules = {"demographics", "outcome", "sic_case_landmark", "c565_renal_history"}
    longitudinal = [
        m for m in modules
        if m not in static_modules and m not in SUPPORT_MODULE_FIELDS
    ]
    if required and longitudinal and not stay_time_upper_bounds:
        raise NativeExportTimeBoundsDependencyError(
            "native_export_v2 requires outcome.los_icu time bounds before "
            "publishing longitudinal modules"
        )
    return {
        "required": required,
        "source": "outcome.los_icu" if stay_time_upper_bounds else "fallback_only",
        "bounded_stays": (stay_time_upper_bounds if isinstance(stay_time_upper_bounds, int)
                          else len(stay_time_upper_bounds)),
    }


def _enforce_native_export_time_axis(
    frame,
    *,
    module: str,
    stay_time_upper_bounds: Dict[int, float],
    database: Optional[str] = None,
):
    """Apply the ICU-relative time contract and return an auditable frame.

    Outcome values are stay-level endpoints with mixed follow-up windows, so
    their shared physical index is ICU admission (0 h).  Longitudinal modules
    retain only the ICU episode with a 24-hour pre/post allowance.  Stays
    without a usable LOS receive a conservative 366-day sanity fallback.
    """
    import numpy as np
    import pandas as pd
    from ..utils.time_units import (
        ICU_TIME_FALLBACK_LIMIT_HOURS,
        ICU_TIME_PRE_ADMISSION_HOURS,
    )

    audit: Dict[str, object] = {
        "policy": "icu_episode_with_24h_pre_post_allowance",
        "excluded_rows": 0,
        "excluded_untimed_empty_rows": 0,
        "excluded_untimed_negative_rrt_criteria_rows": 0,
        "normalized_stay_level_rows": 0,
        "fallback_upper_hours": ICU_TIME_FALLBACK_LIMIT_HOURS,
    }
    identity = next((column for column in _NATIVE_EXPORT_ID_COLUMNS if column in frame), None)
    is_longitudinal = (
        module not in {"demographics", "outcome"}
        and module not in THESIS_SUPPORT_MODULES
        and module not in STAY_LEVEL_SUPPORT_MODULES
    )
    if is_longitudinal and len(frame.index) == 0:
        # The producer may return no coordinates when every concept has
        # zero observations. Keep its value columns and type the axes.
        schema = _native_export_empty_schema_frame(
            module=module, requested_concepts=[], dictionary={},
        )
        identity = identity or "stay_id"
        frame = frame.reset_index(drop=True).assign(
            **{identity: schema["stay_id"], "charttime": schema["charttime"]}
        )
        axes = [identity, "charttime"]
        frame = frame.loc[:, axes + [column for column in frame.columns if column not in axes]]
    elif is_longitudinal and len(frame.index) and identity is None:
        raise ValueError("native export frame has no ICU-stay identity column")

    if "charttime" not in frame.columns:
        audit["policy"] = "not_applicable_stay_level_module"
        return frame, audit

    if module in THESIS_SUPPORT_MODULES:
        audit["policy"] = "frozen_source_icu_hours"
        return frame, audit

    if module == "outcome":
        charttime = pd.to_numeric(frame["charttime"], errors="coerce")
        audit["policy"] = "stay_level_at_icu_admission_with_event_time_companions"
        audit["normalized_stay_level_rows"] = int(
            (charttime.isna() | (charttime != 0.0)).sum()
        )
        if "death_time" in frame.columns and "death" in frame.columns:
            death = frame["death"].astype("boolean")
            death_event = death.eq(True).fillna(False)
            death_time = pd.to_numeric(frame["death_time"], errors="coerce")
            timed = death_time.notna()
            normalized_database = str(database or "").strip().lower()
            audit.update(
                {
                    "event_time_companion": "death_time",
                    "event_time_semantics": native_export_death_time_semantics(
                        normalized_database
                    ),
                    "event_rows": int(death_event.sum()),
                    "timed_event_rows": int((death_event & timed).sum()),
                    "event_time_missing_rows": int((death_event & ~timed).sum()),
                    "event_time_without_event_rows": int((~death_event & timed).sum()),
                    "negative_event_time_rows": int(
                        (death_event & (death_time < 0)).sum()
                    ),
                }
            )
        frame = frame.copy()
        frame["charttime"] = 0.0
        return frame, audit

    if not len(frame.index):
        audit["rows_with_los_bound"] = 0
        return frame, audit

    charttime = pd.to_numeric(frame["charttime"], errors="coerce")
    upper = frame[identity].map(stay_time_upper_bounds).astype("float64")
    upper = upper.fillna(ICU_TIME_FALLBACK_LIMIT_HOURS)
    invalid = charttime.notna() & (
        (charttime < -ICU_TIME_PRE_ADMISSION_HOURS) | (charttime > upper)
    )
    audit["excluded_rows"] = int(invalid.sum())
    audit["rows_with_los_bound"] = int(
        frame[identity].isin(stay_time_upper_bounds).sum()
    )
    kept = frame.loc[~invalid].copy() if bool(invalid.any()) else frame

    # A full outer merge can retain a dependency-only row with no event time.
    # In particular, ``rrt_criteria`` is calculated as a boolean expression, so
    # an otherwise empty row becomes ``False`` instead of remaining missing.
    # It is not a negative observation at an unknown time; it is a merge
    # artifact.  The concept callback already removes this case, but the native
    # publication boundary repeats the guard because later module-wide joins
    # can recreate it.  Positive untimed criteria fail closed.
    null_time = kept["charttime"].isna()
    concept_columns = [
        column
        for column in kept.columns
        if column not in {*_NATIVE_EXPORT_ID_COLUMNS, "charttime"}
    ]
    # Fold one column at a time instead of materialising a dense
    # rows-by-concepts boolean DataFrame at the publication memory peak.
    any_concept_value = pd.Series(False, index=kept.index)
    for column in concept_columns:
        any_concept_value |= kept[column].notna()
    empty_untimed = null_time & ~any_concept_value
    audit["excluded_untimed_empty_rows"] = int(empty_untimed.sum())

    negative_rrt_artifact = pd.Series(False, index=kept.index)
    if module == "renal" and "rrt_criteria" in kept.columns:
        rrt_criteria = kept["rrt_criteria"].astype("boolean")
        positive_untimed = null_time & rrt_criteria.eq(True).fillna(False)
        if bool(positive_untimed.any()):
            sample_ids = (
                kept.loc[positive_untimed, identity].drop_duplicates().head(5).tolist()
            )
            raise ValueError(
                "native renal export contains positive rrt_criteria rows without "
                f"an event time; sample stay_id={sample_ids}"
            )
        other_concepts = [
            column for column in concept_columns if column != "rrt_criteria"
        ]
        other_value = pd.Series(False, index=kept.index)
        for column in other_concepts:
            other_value |= kept[column].notna()
        negative_rrt_artifact = (
            null_time & rrt_criteria.eq(False).fillna(False) & ~other_value
        )
        audit["excluded_untimed_negative_rrt_criteria_rows"] = int(
            negative_rrt_artifact.sum()
        )

    excluded_untimed = empty_untimed | negative_rrt_artifact
    if bool(excluded_untimed.any()):
        kept = kept.loc[~excluded_untimed].copy()
    elif kept is frame:
        return frame, audit

    # Preserve canonical numeric dtype even when every row was excluded.
    kept["charttime"] = pd.to_numeric(kept["charttime"], errors="coerce").astype(
        np.float64
    )
    return kept, audit


def _enforce_native_export_concept_bounds(
    frame,
    *,
    requested_concepts: List[str],
    dictionary,
    database: str | None = None,
) -> Dict[str, Dict[str, object]]:
    """Null values outside declared target-unit bounds in a canonical frame.

    Native-v2 is the final cross-database contract.  Earlier extraction paths
    enforce bounds where possible, but derived concepts and some wide-table
    routes can be created after that guard.  At publication time, keep the row
    and every other concept intact while replacing only the offending numeric
    cell with missing.  This deliberately does not use the loader's
    unit-suspect median escape hatch: a value outside the published target-unit
    contract must never survive in a sealed portable package.

    Returns one audit record per physical concept so the manifest can report
    exactly how many values the final contract excluded.
    """
    import numpy as np

    audit: Dict[str, Dict[str, object]] = {}
    bounds_map = _load_concept_bounds_map()
    for concept in requested_concepts:
        minimum, maximum = bounds_map.get(concept, (None, None))
        from ..concept.sicdb_sources import preserves_raw_cvp

        if preserves_raw_cvp(dictionary.get(concept), database):
            # R5-SIC-001: only the declared SIC raw channel retains rejected values.
            minimum, maximum = None, None
        bounded = _native_export_storage_kind(concept, dictionary) == "float64" and (
            minimum is not None or maximum is not None
        )
        excluded = 0
        stays_all_out = 0
        if bounded:
            out_of_bounds = frame[concept].notna()
            if minimum is not None:
                out_of_bounds &= frame[concept] < float(minimum)
            else:
                out_of_bounds &= False
            if maximum is not None:
                above_maximum = frame[concept].notna() & (
                    frame[concept] > float(maximum)
                )
                out_of_bounds |= above_maximum
            excluded = int(out_of_bounds.sum())
            # Dropped per cell, whatever shares the frame (as in ricu); the
            # stays whose every value is excluded are counted, never refused.
            if excluded and "stay_id" in frame.columns:
                present = frame[concept].notna()
                per_stay = (
                    pd.DataFrame({
                        "stay": frame["stay_id"].to_numpy(),
                        "present": present.to_numpy(),
                        "kept": (present & ~out_of_bounds).to_numpy(),
                    })
                    .groupby("stay", sort=False, dropna=False)[["present", "kept"]]
                    .sum()
                )
                stays_all_out = int(((per_stay["present"] > 0) & (per_stay["kept"] == 0)).sum())
            if excluded:
                frame.loc[out_of_bounds, concept] = np.nan

        record: Dict[str, object] = {
            "excluded_out_of_bounds": excluded,
            "stays_all_out_of_bounds": stays_all_out,
        }
        if bounded:
            record["declared_bounds"] = {
                "minimum": (None if minimum is None else float(minimum)),
                "maximum": (None if maximum is None else float(maximum)),
            }
        audit[concept] = record
    return audit


def _native_export_runtime_provenance(*, source_name: str | None = None) -> Dict[str, object]:
    """Capture enough runtime identity to reproduce or diagnose an export."""
    import hashlib
    import platform
    import sys

    import duckdb
    import pyarrow

    from ..resolver_pool import resolver_pool_config

    # The values this process's resolver pools use (frozen), not a fresh read.
    pool_config = resolver_pool_config()
    package_root = Path(__file__).resolve().parents[1]
    foundation_files = {
        "concept_dictionary_sha256": package_root / "data" / "concept-dict.json",
        "sofa2_dictionary_sha256": package_root / "data" / "sofa2-dict.json",
        "clinical_contracts_sha256": package_root / "data" / "clinical-contracts.json",
        "clinical_contract_validator_sha256": package_root / "clinical_contracts.py",
        "data_sources_sha256": package_root / "data" / "data-sources.json",
    }
    foundation_sha256 = {
        field: hashlib.sha256(path.read_bytes()).hexdigest()
        for field, path in foundation_files.items()
    }
    digest = hashlib.sha256()
    for path in (
        foundation_files["concept_dictionary_sha256"],
        foundation_files["sofa2_dictionary_sha256"],
    ):
        if path.is_file():
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    from ..code_identity import SOURCE_UNKNOWN, installed_dist_version, resolve_code_identity

    # The code identity owner never borrows a commit from a repository that
    # merely contains this package, and says ``unknown`` (with a reason) when
    # neither a checkout nor a build stamp identifies the code.
    code_identity = resolve_code_identity(package_root)
    overlay_metadata = {}
    from ..resources import SIC_CASE_OVERLAY_FILE, SIC_CASE_OVERLAY_SHA256, _is_sic_source, _sic_case_overlay
    if _is_sic_source(source_name):
        _sic_case_overlay()  # Verify the packaged version before binding it.
        overlay_path = package_root / "data" / SIC_CASE_OVERLAY_FILE
        overlay_bytes = overlay_path.read_bytes()
        if hashlib.sha256(overlay_bytes).hexdigest() != SIC_CASE_OVERLAY_SHA256:
            raise ValueError("sic_case_overlay_identity_mismatch")
        digest.update(overlay_path.name.encode("utf-8"))
        digest.update(overlay_bytes)
        overlay_metadata = {"sic_case_overlay_sha256": hashlib.sha256(overlay_bytes).hexdigest()}
    return {
        # The version of the code that ran (its checkout's pyproject, or its
        # stamp); the installed distribution's version is diagnostic only.
        "easyicu_version": code_identity["version"],
        "easyicu_installed_dist_version": installed_dist_version(),
        "easyicu_git_commit": code_identity["commit"],
        "easyicu_git_dirty": code_identity["dirty"],
        "easyicu_git_diff_sha256": code_identity["diff_sha256"],
        "easyicu_code_identity_source": code_identity["source"],
        **(
            {"easyicu_code_identity_reason": code_identity["reason_code"]}
            if code_identity["source"] == SOURCE_UNKNOWN
            else {}
        ),
        "easyicu_import_path": str(package_root),
        "concept_catalog_sha256": digest.hexdigest(),
        **foundation_sha256,
        **overlay_metadata,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pandas_version": pd.__version__,
        "pyarrow_version": pyarrow.__version__,
        "duckdb_version": duckdb.__version__,
        # Calls on a shared loader each hold one of at most N resolvers.
        "resolver_pool_size": pool_config["size"],
        "resolver_pool_wait_seconds": pool_config["wait_seconds"],
    }


def publication_dictionary(database: str):
    """The effective dictionary a publication of ``database`` is judged against.

    The shipped dictionary with that source's overlay (e.g. SIC's case-duration
    concepts): the same object the native publisher binds columns to, and the
    one the classless gate must use (never a reloaded base dictionary).
    """
    return load_dictionary(include_sofa2=True, source_name=str(database).strip().lower())


def _refuse_classless_non_numeric(
    drops_by_module: Mapping, *, database: str, dictionary
) -> None:
    """Refuse a run in which a classless, unbounded concept lost non-numeric values.

    Such a concept is numeric only by default (ricu ``num_cncpt``); its text
    would otherwise become NaN without a declaration. Every module's counts
    are checked FIRST, before any aggregation, so no other module's read can
    hide an anomaly. ``dictionary`` is the run's effective dictionary (with
    any source-specific overlay), never a reloaded base one. Raises the typed
    ``ConceptValueKindUndeclared`` naming the concept and the count.
    """
    from ..concept.value_kind import ConceptValueKindUndeclared, implicitly_numeric
    from ..source_bounds import count_value, non_numeric_by_concept, small_count

    offending: Dict[str, List[str]] = {}
    for module in sorted(drops_by_module or {}):
        for concept, tables in ((drops_by_module or {})[module] or {}).items():
            if any(
                count_value((counts or {}).get("non_numeric_values", 0)) > 0
                for counts in (tables or {}).values()
            ):
                offending.setdefault(concept, []).append(module)
    if not offending:
        return
    totals = non_numeric_by_concept(*(drops_by_module or {}).values())
    for name in sorted(offending):
        definition = dictionary[name] if name in dictionary.keys() else None
        if definition is None or implicitly_numeric(definition):
            raise ConceptValueKindUndeclared(
                concept_id=name, database=database,
                class_name=None if definition is None else definition.class_name,
                detail=(
                    f"{small_count(totals.get(name, 1))} source value(s) do not parse as "
                    "numbers, and the concept is numeric only by default (no class, no "
                    f"numeric bounds); modules: {', '.join(offending[name])}"
                ),
            )


def source_value_publication(
    module_results: Mapping, modules: Sequence[str], *, database: str, dictionary
) -> Dict[str, object]:
    """The one pre-commit gate and count fields of every publication format.

    ``module_results`` maps a module to its result (``source_bounds`` with the
    private per-stay ledger when it was counted in this process). A module
    whose result has no ``source_bounds`` was never counted (an old receipt,
    an uncounted producer): it is listed as ``audit_unknown``, never zero.
    The classless refusal runs first on every module; then the run-level
    union and the QC rows are computed. Only the de-identified aggregate is
    returned for publication (counts, 1-9 as ``"<10"``, no ledger).
    """
    from ..io.data_quality import source_bounds_warnings, source_value_coercion_warnings
    from ..source_bounds import (
        AUDIT_UNKNOWN,
        BOUNDARY_FIELD,
        INSTRUMENT_FIELD,
        INTENTIONAL_FIELD,
        coercion_union,
        public_bounds,
        small_count,
    )

    internal: Dict[str, dict] = {}
    audit: Dict[str, str] = {}
    for module in modules:
        module_result = (module_results or {}).get(module) or {}
        counts = module_result.get("source_bounds")
        if not isinstance(counts, Mapping):
            audit[module] = AUDIT_UNKNOWN
            counts = {}
        internal[module] = dict(counts)
    _refuse_classless_non_numeric(internal, database=database, dictionary=dictionary)
    public = {module: public_bounds(internal[module]) for module in modules}
    # Side categories, each its own aggregate (never losses): rows naming an
    # instrument, values missing on purpose, callback reads the boundary net
    # could not judge (typed audit_unknown).
    union_rows = coercion_union(internal)
    side_rows = {
        field: [
            {"concept": concept, "source_table": table,
             field: small_count(row[field]), "union": row["union"]}
            for concept, tables in union_rows.items()
            for table, row in tables.items()
            if row.get(field)
        ]
        for field in (INSTRUMENT_FIELD, INTENTIONAL_FIELD, BOUNDARY_FIELD)
    }
    union = {
        concept: {
            table: {
                **{key: (small_count(value) if isinstance(value, int) else value)
                   for key, value in row.items()},
            }
            for table, row in tables.items()
        }
        for concept, tables in union_rows.items()
    }
    return {
        "source_bounds_drops": public,
        "source_values_not_numeric": union,
        "source_bounds_audit": audit,
        "qc_warnings": {
            "source_bounds_suspect": source_bounds_warnings(public),
            "source_values_not_numeric": source_value_coercion_warnings(internal),
            **{field: rows for field, rows in side_rows.items() if rows},
            **(
                {"source_value_counts_audit_unknown": [
                    {"module": module, "reason": AUDIT_UNKNOWN} for module in sorted(audit)
                ]}
                if audit else {}
            ),
        },
    }


def module_results_from_producer_manifests(
    root: Path, modules: Sequence[str], *, label: str = "module"
) -> Dict[str, Dict[str, object]]:
    """Module results for publication read back from published producer manifests.

    The one path by which a recovery or republication passes each module's
    full counts to :func:`_publish_native_export_v2`: ``errors`` and
    ``source_bounds`` (published counts, without ledgers) plus the runtime
    receipts, including typed absence codes. The publisher records missing
    ``source_bounds`` as ``audit_unknown``.
    """
    import json

    results: Dict[str, Dict[str, object]] = {}
    for module in modules:
        path = Path(root) / f"{module}.manifest.json"
        # No producer manifest: no counts (audit_unknown); the publisher
        # itself refuses a module whose files it cannot bind.
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        entry: Dict[str, object] = {
            "errors": list(manifest.get("errors") or []),
            "elapsed": float(manifest.get("elapsed_sec") or 0.0),
            "peak_rss_mb": float(manifest.get("peak_rss_mb") or 0.0),
            "peak_working_set_mb": float(manifest.get("peak_working_set_mb") or 0.0),
        }
        if isinstance(manifest.get("source_bounds"), Mapping):
            entry["source_bounds"] = dict(manifest["source_bounds"])
        if isinstance(manifest.get("typed_absence_reasons"), Mapping):
            entry["typed_absence_reasons"] = dict(manifest["typed_absence_reasons"])
        if isinstance(manifest.get("stream_failure"), Mapping):
            entry["stream_failure"] = dict(manifest["stream_failure"])
        if manifest.get("reason_code"):
            entry["reason_code"] = manifest["reason_code"]
        if manifest.get("resource_plan") is not None:
            entry["resource_plan"] = manifest["resource_plan"]
        results[module] = entry
    return results


_NATIVE_EXPORT_FIRST_ERROR_LIMIT = 240


def _native_export_module_failure(module_result: Mapping, first_error: object) -> Dict[str, str]:
    if isinstance(first_error, Mapping):
        reason_code = first_error.get("reason_code")
        message = first_error.get("message") or first_error.get("error") or first_error
    else:
        reason_code = getattr(first_error, "reason_code", None) or getattr(first_error, "failure_class", None)
        message = first_error
    stream_failure = module_result.get("stream_failure") or {}
    reason_code = (
        reason_code or module_result.get("reason_code")
        or stream_failure.get("reason_code") or stream_failure.get("failure_class")
        or "module_extraction_failed"
    )
    error_text = str(message)
    if len(error_text) > _NATIVE_EXPORT_FIRST_ERROR_LIMIT:
        error_text = error_text[:_NATIVE_EXPORT_FIRST_ERROR_LIMIT - 3] + "..."
    return {"reason_code": str(reason_code), "first_error": error_text}


def _publish_native_export_v2(
    *,
    database: str,
    data_path: str,
    output_dir: str,
    modules: List[str],
    max_patients: Optional[int],
    result: Dict,
    concept_projection: Optional[Mapping[str, Sequence[str]]] = None,
    require_stay_time_bounds: bool = False,
    expected_patient_ids: Optional[Sequence] = None,
) -> Dict[str, object]:
    """Seal completed grouped-module files as one native-v2 package.

    The raw database has already been consumed by the grouped workers. This
    finalization reads only the newly written parquet files once, to validate
    their physical values and bind each column to producer-owned metadata. A
    partial extraction never gets a root native manifest.
    """
    import json
    from datetime import datetime, timezone

    from ..concept.export_metadata import (
        ExportMetadataError,
        build_export_file_metadata_binding,
        missing_primary_metadata_concepts,
    )
    from ..concept.metadata_sidecar import (
        EXPORT_PHYSICAL_SCOPE,
        ColumnMetadataSidecar,
        write_content_addressed_sidecar,
    )
    from ..concept.thesis_support import FIRST_IN_HOSP_SOURCE_KEY, has_frozen_first_in_hosp
    from ..config import load_src_cfg

    output_root = Path(output_dir)
    root_manifest = output_root / "_manifest.json"
    if root_manifest.exists() or root_manifest.is_symlink():
        raise ValueError(
            "native_export_v2 refuses an existing root _manifest.json; "
            "use a fresh output directory"
        )

    module_results = result.get("modules", {})
    failures = {}
    cause = None
    for module in sorted(modules):
        module_result = module_results.get(module) or {}
        errors = list(module_result.get("errors") or [])
        if errors:
            first_error = errors[0]
            failures[module] = _native_export_module_failure(module_result, first_error)
            if cause is None and isinstance(first_error, BaseException):
                cause = first_error
    missing_module_results = sorted(module for module in modules if module not in module_results)
    if failures or missing_module_results:
        # Worker manifests carry serialized diagnostics. Only an in-process
        # exception object can supply a Python cause at this boundary.
        raise ValueError(
            "native_export_v2 requires every requested module to finish before "
            f"publication (failures={list(failures)}, missing_results={missing_module_results}, "
            f"failure_details={failures})"
        ) from cause

    # Structural non-availability (for example, a database without a Sepsis-3
    # source) is not an extraction failure. It has no physical file and must not
    # be silently given a typed binding; record it separately and select only
    # the files the producer actually materialized.
    unavailable_modules: List[Dict[str, object]] = []
    # Native-v2 promises one physical parquet per requested module. A database
    # may be structurally unable to produce an entire module (for example,
    # Sepsis-3 in a source without infection timestamps). Seal that absence as
    # a zero-row parquet with the same typed physical schema instead of making
    # downstream code branch on missing files.
    published_modules = list(modules)

    normalized_database = str(database).strip().lower()
    dictionary = publication_dictionary(normalized_database)
    source_config = load_src_cfg(normalized_database)
    class_prefixes = tuple(
        str(value).strip().lower()
        for value in source_config.class_prefix
        if str(value).strip()
    )
    requested_concept_plan = {
        module: list(EXTRACT_MODULES[module]) for module in published_modules
    }
    if concept_projection is not None:
        unknown_modules = set(concept_projection) - set(published_modules)
        if unknown_modules:
            raise ValueError(
                "native_export_v2 concept projection references unpublished "
                f"modules: {sorted(unknown_modules)}"
            )
        for module, raw_concepts in concept_projection.items():
            projected = list(dict.fromkeys(str(value) for value in raw_concepts))
            if not projected:
                raise ValueError(
                    "native_export_v2 concept projection cannot be empty for "
                    f"module {module!r}"
                )
            unknown_concepts = set(projected) - set(EXTRACT_MODULES[module])
            if unknown_concepts:
                raise ValueError(
                    "native_export_v2 concept projection contains concepts outside "
                    f"module {module!r}: {sorted(unknown_concepts)}"
                )
            requested_concept_plan[module] = projected
    concept_plan: Dict[str, List[str]] = {}
    unavailable_concepts: List[Dict[str, str]] = []
    files: List[Dict[str, object]] = []
    file_bindings = []
    temporary_module_files: List[tuple[Path, Path]] = []
    outcome_source = output_root / "outcome.parquet"
    stay_time_upper_bounds: Dict[int, float] = {}
    if outcome_source.is_file() and not outcome_source.is_symlink():
        stay_time_upper_bounds = _native_export_stay_time_upper_bounds(
            pd.read_parquet(outcome_source)
        )
    time_window_authority = _native_export_time_window_authority(
        # A structurally unavailable event table contains no longitudinal
        # observations and needs no stay bounds merely to seal its absence.
        modules=[module for module in published_modules if not (
            module in NATIVE_EVENT_MODULES
            and ((result.get("modules", {}).get(module) or {}).get("event_receipt") or {}).get("status") == "NOT_AVAILABLE"
        )],
        stay_time_upper_bounds=stay_time_upper_bounds,
        required=bool(require_stay_time_bounds),
    )
    pinned_outcome_stays = result.get("pinned_outcome_stays")
    if pinned_outcome_stays is not None:
        time_window_authority = {
            "required": True,
            "source": "pinned_outcome.los_icu",
            "bounded_stays": pinned_outcome_stays,
        }
    eicu_tidal_volume_age_lookup = None
    if normalized_database == "eicu" and "ventilator" in published_modules:
        eicu_tidal_volume_age_lookup = _load_eicu_tidal_volume_age_lookup(output_root)

    for module in published_modules:
        relative_path = f"{module}.parquet"
        source_parquet = output_root / relative_path
        physical_output_missing = not source_parquet.is_file()
        if physical_output_missing and module == FIRST_IN_HOSP_FROZEN and has_frozen_first_in_hosp(normalized_database):
            raise FirstInHospProducerError("first_in_hosp_worker_file_missing")
        source_rows = 0
        if physical_output_missing:
            original_columns = {"stay_id"}
        else:
            import pyarrow.parquet as _source_pq

            source_file = _source_pq.ParquetFile(source_parquet)
            source_rows = int(source_file.metadata.num_rows)
            source_names = list(source_file.schema_arrow.names)
            if len(set(source_names)) != len(source_names):
                raise ValueError("native export frame has duplicate physical columns")
            original_columns = set(source_names)
        produced_concepts: Optional[set[str]] = (
            set() if physical_output_missing else None
        )
        module_manifest = {}
        module_manifest_path = output_root / f"{module}.manifest.json"
        if (
            not physical_output_missing
            and module_manifest_path.is_file()
            and not module_manifest_path.is_symlink()
        ):
            module_manifest = json.loads(
                module_manifest_path.read_text(encoding="utf-8")
            )
            saved = module_manifest.get("saved")
            if isinstance(saved, dict):
                produced_concepts = set()
                for saved_name, record in saved.items():
                    if isinstance(saved_name, str) and module != FIRST_IN_HOSP_FROZEN:
                        produced_concepts.add(saved_name)
                    if isinstance(record, dict):
                        produced_concepts.update(
                            concept
                            for concept in (record.get("concepts") or [])
                            if isinstance(concept, str)
                        )
        # A sealed structural placeholder is a real zero-row parquet.  On a
        # later metadata-only republish, file existence alone must not turn it
        # into an "available" module.  The producer manifest's empty ``saved``
        # mapping is the authoritative evidence that no physical concept was
        # produced.  Preserve that status so native-v2 publication is
        # idempotent.
        whole_module_unavailable = physical_output_missing or (
            source_rows == 0 and produced_concepts == set()
        )
        typed_absences = (result["modules"].get(module) or {}).get("typed_absence_reasons") or {}
        shared_reason = None
        if whole_module_unavailable:
            reasons = {
                typed_absences.get(concept) for concept in requested_concept_plan[module]
            }
            if len(reasons) == 1:
                shared_reason = reasons.pop()
            unavailable_modules.append(
                {
                    "module": module,
                    "reason": shared_reason or "producer_returned_no_physical_output",
                    "concept_ids": list(EXTRACT_MODULES[module]),
                }
            )
        structurally_unavailable = {
            concept
            for concept in requested_concept_plan[module]
            if produced_concepts is not None and concept not in produced_concepts
        }
        concept_plan[module] = [
            concept
            for concept in requested_concept_plan[module]
            if concept not in structurally_unavailable
        ]
        if shared_reason is None:
            unavailable_concepts.extend(
                {
                    "module": module,
                    "concept": concept,
                    "reason": typed_absences.get(concept) or "producer_returned_no_physical_column",
                }
                for concept in requested_concept_plan[module]
                if concept in structurally_unavailable
                and (not whole_module_unavailable or concept in typed_absences)
            )
        # A module manifest is the only producer-owned evidence that a concept
        # is structurally unavailable. Without that evidence, a missing selected
        # physical column is a publication error, not an all-null placeholder.
        missing_selected_columns = [
            concept
            for concept in concept_plan[module]
            if concept not in original_columns
        ]
        if missing_selected_columns:
            for temporary, _destination in temporary_module_files:
                temporary.unlink(missing_ok=True)
            raise ValueError(
                "native_export_v2 cannot seal selected concepts without a primary "
                f"physical binding: {missing_selected_columns}"
            )

        temporary_parquet = None
        frame = None
        try:
            temporary_parquet = output_root / f".{module}.native-v2.tmp.parquet"
            if temporary_parquet.exists() or temporary_parquet.is_symlink():
                raise ValueError(
                    f"native_export_v2 refuses stale temporary file: "
                    f"{temporary_parquet}"
                )
            arrow_result = None
            if module in NATIVE_EVENT_MODULES:
                from .event_extraction import publish_event_table

                arrow_result = publish_event_table(
                    source_parquet=source_parquet, temporary_parquet=temporary_parquet,
                    module=module, stay_time_upper_bounds=stay_time_upper_bounds,
                )
            elif not physical_output_missing:
                arrow_result = _try_publish_native_export_arrow_fast_path(
                    source_parquet=source_parquet,
                    temporary_parquet=temporary_parquet,
                    module=module,
                    requested_concepts=requested_concept_plan[module],
                    dictionary=dictionary,
                    stay_time_upper_bounds=stay_time_upper_bounds,
                    database=normalized_database,
                    eicu_tidal_volume_age_lookup=eicu_tidal_volume_age_lookup,
                )
            if arrow_result is None:
                # Demographics has a concept-wise nearest-time selection policy;
                # small duplicate-bearing longitudinal modules also use this
                # exact fallback. No large table may enter it merely because
                # the Arrow path found keys that need consolidation.
                if physical_output_missing:
                    key = DATABASE_ID_CONFIG[normalized_database]["id_col"] if module == FIRST_IN_HOSP_FROZEN else "stay_id"
                    frame = pd.DataFrame({key: pd.Series([], dtype="int64")})
                else:
                    if module == "demographics" or module in STAY_GRAIN_SUPPORT_MODULES:
                        fallback_size = _native_export_pandas_fallback_size(
                            source_parquet
                        )
                        if not _native_export_pandas_fallback_is_bounded(fallback_size):
                            raise ValueError(
                                f"native export {module} consolidation exceeds "
                                "the bounded pandas fallback "
                                f"({fallback_size=})"
                            )
                    frame = pd.read_parquet(source_parquet)
                source_charttime = (
                    frame["charttime"].copy()
                    if module == "demographics" and "charttime" in frame
                    else None
                )
                frame = _canonicalise_native_export_frame(
                    frame,
                    module=module,
                    requested_concepts=requested_concept_plan[module],
                    dictionary=dictionary,
                    database=normalized_database,
                )
                semantic_audit = _enforce_eicu_tidal_volume_publication_semantics(
                    frame,
                    database=normalized_database,
                    module=module,
                    age_lookup=eicu_tidal_volume_age_lookup,
                )
                frame, time_axis_audit = _enforce_native_export_time_axis(
                    frame,
                    module=module,
                    stay_time_upper_bounds=stay_time_upper_bounds,
                    database=normalized_database,
                )
                if module == "demographics":
                    # Treat target-unit bound violations as missing before choosing
                    # the nearest static value. A corrupt +0.1 h height must not
                    # mask a valid -2 h height and then leave the stay empty.
                    bounds_audit = _enforce_native_export_concept_bounds(
                        frame,
                        requested_concepts=requested_concept_plan[module],
                        dictionary=dictionary,
                        database=normalized_database,
                    )
                    frame, row_grain_audit = _consolidate_native_export_row_grain(
                        frame,
                        module=module,
                        requested_concepts=requested_concept_plan[module],
                        dictionary=dictionary,
                        source_charttime=source_charttime,
                        database=normalized_database,
                    )
                    post_consolidation_bounds = _enforce_native_export_concept_bounds(
                        frame,
                        requested_concepts=requested_concept_plan[module],
                        dictionary=dictionary,
                        database=normalized_database,
                    )
                    for concept, post_audit in post_consolidation_bounds.items():
                        for field in ("excluded_out_of_bounds", "stays_all_out_of_bounds"):
                            bounds_audit[concept][field] = int(
                                bounds_audit[concept].get(field, 0)
                            ) + int(post_audit.get(field, 0))
                else:
                    # Null physical bound violations before taking a duplicate-key
                    # median; otherwise two invalid source values could average to
                    # a plausible value and survive the publication contract.
                    bounds_audit = _enforce_native_export_concept_bounds(
                        frame,
                        requested_concepts=requested_concept_plan[module],
                        dictionary=dictionary,
                        database=normalized_database,
                    )
                    frame, row_grain_audit = _consolidate_native_export_row_grain(
                        frame,
                        module=module,
                        requested_concepts=requested_concept_plan[module],
                        dictionary=dictionary,
                        database=normalized_database,
                    )
                row_grain_audit["publication_backend"] = (
                    "pandas_bounded_row_grain_fallback"
                    if not physical_output_missing
                    else "pandas_structural_placeholder"
                )
                import pyarrow as pa
                import pyarrow.parquet as pq

                table = pa.Table.from_pandas(frame, preserve_index=False)
                if module == FIRST_IN_HOSP_FROZEN and not physical_output_missing:
                    lineage, receipt = _first_in_hosp_producer_receipt(source_file.schema_arrow)
                    frame.attrs["thesis_support"] = receipt
                    table = table.replace_schema_metadata({
                        **(table.schema.metadata or {}),
                        FIRST_IN_HOSP_SOURCE_KEY: lineage,
                    })
                if module == "sofa1_score" and source_rows:
                    # The Arrow preflight above verified the producer's basis
                    # before choosing this bounded duplicate-key fallback.
                    table = table.replace_schema_metadata({
                        **(table.schema.metadata or {}),
                        _SOFA1_TIME_BASIS_KEY: _SOFA1_TIME_BASIS,
                    })
                pq.write_table(table, temporary_parquet, compression="snappy")
                del table
                metadata_frame = frame
                published_rows = int(frame.shape[0])
                concept_non_null = {
                    concept: int(frame[concept].notna().sum())
                    for concept in requested_concept_plan[module]
                }
            else:
                time_axis_audit = arrow_result["time_axis_audit"]
                bounds_audit = arrow_result["bounds_audit"]
                semantic_audit = arrow_result["semantic_audit"]
                row_grain_audit = arrow_result["row_grain_audit"]
                metadata_frame = arrow_result["schema_frame"]
                published_rows = int(arrow_result["rows"])
                concept_non_null = dict(arrow_result["concept_non_null"])
            supp_o2_audit = _enforce_native_export_supp_o2_support(
                temporary_parquet,
                module=module,
            )
            if supp_o2_audit is not None:
                semantic_audit["supp_o2"] = supp_o2_audit
                removed_claims = int(
                    supp_o2_audit["excluded_semantically_invalid"]
                )
                removed_rows = int(supp_o2_audit["empty_rows_removed"])
                concept_non_null["supp_o2"] -= removed_claims
                if concept_non_null["supp_o2"] < 0:
                    raise RuntimeError(
                        "native supplemental-oxygen support repair produced a "
                        "negative non-null count"
                    )
                published_rows -= removed_rows
                removed_null_time_rows = int(
                    supp_o2_audit["empty_null_charttime_rows_removed"]
                )
                null_charttime_rows_after = int(
                    row_grain_audit["null_charttime_rows_after"]
                )
                if (
                    published_rows < 0
                    or removed_null_time_rows > null_charttime_rows_after
                ):
                    raise RuntimeError(
                        "native supplemental-oxygen support repair produced "
                        "inconsistent row-grain counts"
                    )
                row_grain_audit["published_rows"] = published_rows
                row_grain_audit["semantic_rows_excluded"] = removed_rows
                row_grain_audit["null_charttime_rows_after"] = (
                    null_charttime_rows_after - removed_null_time_rows
                )
            _canonicalise_native_export_row_order(temporary_parquet, module=module)
            binding = build_export_file_metadata_binding(
                relative_path=relative_path,
                module=module,
                frame=metadata_frame,
                concept_ids=concept_plan[module],
                database=normalized_database,
                database_class_prefixes=class_prefixes,
                dictionary=dictionary,
            )
        except ExportMetadataError as exc:
            for temporary, _destination in temporary_module_files:
                temporary.unlink(missing_ok=True)
            if temporary_parquet is not None:
                temporary_parquet.unlink(missing_ok=True)
            raise ValueError(
                f"native_export_v2 cannot seal {relative_path}: {exc.error}"
            ) from exc
        except Exception:
            for temporary, _destination in temporary_module_files:
                temporary.unlink(missing_ok=True)
            if temporary_parquet is not None:
                temporary_parquet.unlink(missing_ok=True)
            raise
        temporary_module_files.append((temporary_parquet, output_root / relative_path))
        file_bindings.append(binding)
        concept_status = {}
        for concept in requested_concept_plan[module]:
            non_null = int(concept_non_null[concept])
            if concept in structurally_unavailable:
                availability = "structurally_unavailable_placeholder"
            elif non_null == 0:
                availability = "produced_all_null"
            else:
                availability = "available"
            status = {
                "availability": availability,
                "non_null": non_null,
                "excluded_out_of_bounds": bounds_audit[concept][
                    "excluded_out_of_bounds"
                ],
                "stays_all_out_of_bounds": int(
                    bounds_audit[concept].get("stays_all_out_of_bounds", 0)
                ),
                # Source values the loaders dropped by the declared bounds,
                # per source table (source_bounds); counts only.
                "source_bounds": public_bounds({
                    concept: ((result["modules"].get(module) or {}).get("source_bounds") or {}).get(concept)
                    or {}
                }).get(concept, {}),
            }
            if concept in semantic_audit:
                status["excluded_semantically_invalid"] = int(
                    semantic_audit[concept].get("excluded_semantically_invalid", 0)
                )
            if "declared_bounds" in bounds_audit[concept]:
                status["declared_bounds"] = bounds_audit[concept]["declared_bounds"]
            concept_status[concept] = status
        import pyarrow.parquet as _pq

        physical_schema = {
            field.name: str(field.type) for field in _pq.read_schema(temporary_parquet)
        }
        parquet_sha256 = _native_export_file_sha256(temporary_parquet)
        parquet_bytes = temporary_parquet.stat().st_size
        files.append(
            {
                "file": relative_path,
                "module": module,
                "availability": (
                    "structurally_unavailable"
                    if whole_module_unavailable
                    else "available"
                ),
                "concepts": len(concept_plan[module]),
                "concept_ids": concept_plan[module],
                "physical_concept_ids": requested_concept_plan[module],
                "producer_rows": source_rows,
                "rows": published_rows,
                "physical_schema": physical_schema,
                "parquet_sha256": parquet_sha256,
                "parquet_bytes": parquet_bytes,
                "primary_key": row_grain_audit["primary_key"],
                "row_grain": row_grain_audit["row_grain"],
                "row_grain_audit": row_grain_audit,
                "time_axis_audit": time_axis_audit,
                "semantic_audit": semantic_audit,
                "concept_status": concept_status,
                "merge_empty_index_filled": list(
                    (result["modules"].get(module) or {}).get("merge_empty_index_filled") or []
                ),
                "column_metadata_columns": list(binding.columns),
            }
        )
        if module in THESIS_SUPPORT_MODULES:
            from ..concept.thesis_support import thesis_support_manifest

            files[-1]["thesis_support"] = (
                module_manifest.get("pinned_thesis_support")
                or metadata_frame.attrs.get("thesis_support")
                or thesis_support_manifest(
                    module, normalized_database,
                    produced_concepts if produced_concepts is not None else concept_plan[module],
                )
            )
        if module in SUBHOUR_MODULE_INTERVALS:
            # Resolution evidence for a sub-hour gate: per-signal gaps in
            # minutes, aggregates only (owner: concept/minute_resolution.py).
            files[-1]["time_resolution"] = {
                "interval_minutes": SUBHOUR_MODULE_INTERVALS[module].total_seconds() / 60.0,
                "signals": resolution_summary(
                    temporary_parquet,
                    id_column=row_grain_audit["primary_key"][0],
                    concepts=requested_concept_plan[module],
                ),
            }
        if module in NATIVE_EVENT_MODULES:
            files[-1]["event_receipt"] = (result["modules"].get(module) or {}).get("event_receipt", {})
        # Prevent the previous fallback frame from overlapping the next
        # ``read_parquet`` RHS. Return unused Arrow pages as well so a 19-file
        # package does not appear cumulatively resident to the OS.
        frame = None
        metadata_frame = None
        try:
            import pyarrow as _pa

            _release_stream_batch_memory(_pa)
        except Exception:
            pass

    missing_primary = missing_primary_metadata_concepts(
        concept_plan=concept_plan,
        file_bindings=file_bindings,
    )
    if missing_primary:
        for temporary, _destination in temporary_module_files:
            temporary.unlink(missing_ok=True)
        raise ValueError(
            "native_export_v2 cannot seal selected concepts without a primary "
            f"physical binding: {missing_primary}"
        )

    # No final module is replaced until every file has passed canonical schema
    # projection and typed metadata binding.
    for temporary, destination in temporary_module_files:
        os.replace(temporary, destination)

    sidecar = ColumnMetadataSidecar(
        source_database=normalized_database,
        source_database_class_prefixes=class_prefixes,
        scope=EXPORT_PHYSICAL_SCOPE,
        files=tuple(file_bindings),
    )
    sidecar_ref = write_content_addressed_sidecar(output_root, sidecar)
    module_timings = {
        module: float((result.get("modules", {}).get(module) or {}).get("elapsed") or 0)
        for module in modules
    }
    module_peak_rss_mb = {
        module: float(
            (result.get("modules", {}).get(module) or {}).get("peak_rss_mb") or 0
        )
        for module in modules
    }
    module_peak_working_set_mb = {
        module: float(
            (result.get("modules", {}).get(module) or {}).get("peak_working_set_mb")
            or 0
        )
        for module in modules
    }
    from ..databases.time_origin import SIC_CARE_UNIT_ORIGIN, native_export_time_origin

    export_time_origin = native_export_time_origin(normalized_database)
    sic_source_clock = export_time_origin == SIC_CARE_UNIT_ORIGIN
    manifest = {
        "schema_version": _NATIVE_EXPORT_SCHEMA_V2,
        "contract_revision": "native_v2_clinical_contract_provenance_20260812",
        "database": normalized_database,
        "data_path": str(data_path),
        "format": "parquet",
        "max_patients": max_patients,
        "generated": datetime.now(timezone.utc).isoformat(),
        "export_kind": "grouped_module_extraction",
        "canonical_physical_schema": {
            "identity_column": "stay_id",
            "time_column": "charttime",
            "time_origin": export_time_origin,
            "time_unit": "h",
            **({"clinical_scope_note": (
                "SICdb stay_id is CaseID; the time origin is the first intensive "
                "or intermediate care transfer. Row-grain tokens describe "
                "physical keys and do not certify a contiguous ICU-only episode."
            )} if sic_source_clock else {}),
            "time_window_policy": (
                "frozen hourly spine or recorded-span eligibility from pinned outcome.los_icu"
                if pinned_outcome_stays is not None
                else ("longitudinal modules: source care-unit interval with 24h pre/post allowance "
                 "bound by outcome.los_icu; outcome: stay-level at first intensive or "
                 "intermediate care transfer" if sic_source_clock else
                 "longitudinal modules: ICU episode with 24h pre/post allowance "
                 "bound by outcome.los_icu; outcome: stay-level at ICU admission")
                if stay_time_upper_bounds
                else ("longitudinal modules: 24h before source care-unit transfer and "
                      "366-day safety fallback without outcome.los_icu authority; outcome: "
                      "stay-level at first intensive or intermediate care transfer"
                      if sic_source_clock else
                      "longitudinal modules: 24h pre-admission and 366-day safety "
                      "fallback without outcome.los_icu authority; outcome: stay-level "
                      "at ICU admission")
            ),
            "concept_order": "module_catalog",
            "unavailable_representation": "typed_all_null_placeholder",
            "declared_bounds_policy": "out_of_range_to_null",
            "row_grain_contract": {
                "demographics": {
                    "row_grain": "one_row_per_icu_stay",
                    "primary_key": ["stay_id"],
                },
                "all_other_modules": {
                    "row_grain": "one_row_per_icu_stay_relative_hour",
                    "primary_key": ["stay_id", "charttime"],
                    "null_key_equality": "nulls_equal",
                },
                **{entry["module"]: {"row_grain": entry["row_grain"], "primary_key": entry["primary_key"]}
                   for entry in files if entry["module"] in STAY_GRAIN_SUPPORT_MODULES},
                **{module: {"row_grain": NATIVE_EVENT_MODULES[module].row_grain,
                            "primary_key": list(NATIVE_EVENT_MODULES[module].primary_key)}
                   for module in modules if module in NATIVE_EVENT_MODULES},
            },
        },
        "module_timings_seconds": module_timings,
        "module_peak_rss_mb": module_peak_rss_mb,
        "module_peak_working_set_mb": module_peak_working_set_mb,
        "stream_retry_history": list(result.get("stream_retry_history", [])),
        **({"rss_guard": result["rss_guard"]} if "rss_guard" in result else {}),
        "stream_resume_events": {
            module: list(result["modules"][module]["stream_resume_events"])
            for module in modules
            if (result.get("modules", {}).get(module) or {}).get("stream_resume_events")
        },
        "stream_batches": {
            module: list(result["modules"][module]["stream_batches"])
            for module in modules
            if (result.get("modules", {}).get(module) or {}).get("stream_batches")
        },
        "resource_plan": result.get("resource_plan"),
        "module_resource_plans": result.get("module_resource_plans"),
        "resource_budget_mb": result.get("resource_budget_mb"),
        **({"resource_budget": result["resource_budget"]} if "resource_budget" in result else {}),
        "resource_execution_limits": result.get("resource_execution_limits"),
        "resource_execution_limits_scope": result.get("resource_execution_limits_scope"),
        "module_execution_limits": result.get("module_execution_limits"),
        "overridden_modules": result.get("overridden_modules"),
        "time_window_authority": time_window_authority,
        "runtime_provenance": {
            **_native_export_runtime_provenance(source_name=normalized_database),
            "seal_publication_closure": result.get("seal_publication_closure"),
        },
        "unavailable_modules": unavailable_modules,
        "unavailable_concepts": unavailable_concepts,
        "concept_selection": {
            "mode": "all_in_selected_modules",
            "modules": concept_plan,
        },
        "files": files,
        "feature_definitions": {"included": False},
        "column_metadata": sidecar_ref.to_dict(),
        # Every member records parquet_sha256/parquet_bytes; readers require them.
        "member_integrity": {"algorithm": "sha256", "scope": "every_member"},
    }
    if result.get("storage_fallbacks"):
        # Published (a corrupt cache falls back to its true source), but marked.
        manifest["storage_fallbacks"] = list(result["storage_fallbacks"])
    # Values outside declared bounds are dropped, never refused: the receipt
    # carries the totals and the release QC warns on suspect sources.
    # Source values of a declared numeric concept that were not numbers are
    # counted in the same records (non_numeric_values); a classless concept
    # with any of them refuses publication (B-IMPLICIT-GATE), judged against
    # this run's effective dictionary. Shared by every publication format.
    manifest.update(source_value_publication(
        result.get("modules") or {}, modules, database=database, dictionary=dictionary
    ))
    if result.get("storage_reads"):
        manifest["storage_reads"] = list(result["storage_reads"])
    if result.get("storage_binding"):
        manifest["storage_binding"] = dict(result["storage_binding"])
    if "storage_consumed" in result:
        manifest["storage_consumed"] = list(result["storage_consumed"])
    if "storage_unavailable" in result:
        manifest["storage_unavailable"] = list(result["storage_unavailable"])
    if "sepsis3_sofa1" in modules:
        context_ref = (result["modules"]["sepsis3_sofa1"].get("derivation_contexts") or {}).get(
            "sep3_sofa1"
        )
        manifest["derivation_contexts"] = {"sep3_sofa1": seal_context(
            output_root, manifest, context=context_ref,
            upper_bounds=stay_time_upper_bounds, expected_ids=expected_patient_ids,
        )}
        if context_ref is not None:
            manifest["derivation_validation"] = validate_derivation_manifest(
                output_root, manifest, expected_patient_ids=expected_patient_ids
            )
    temporary_manifest = output_root / ".native-export-v2-manifest.tmp"
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    temporary_manifest.write_bytes(manifest_bytes)
    os.replace(temporary_manifest, root_manifest)
    # The marker belongs to the transaction that opened it (extraction, a
    # staged-refresh recovery, a release republication), which clears it after
    # its own final receipts; publishing a package never clears it here.
    return {
        "manifest": str(root_manifest),
        # Hash the producer's sealed bytes, never re-trust a subsequent read.
        "manifest_sha256": __import__("hashlib").sha256(manifest_bytes).hexdigest(),
        "column_metadata": sidecar_ref.file,
        "column_metadata_sha256": sidecar_ref.sha256,
        "output_validation_reads": len(files),
    }


class FirstInHospProducerError(RuntimeError):
    """The frozen stay predicate cannot be published without worker evidence."""

    def __init__(self, reason_code: str):
        self.reason_code = reason_code
        super().__init__(reason_code)


def _first_in_hosp_producer_receipt(schema):
    import json

    from ..concept.thesis_support import FIRST_IN_HOSP_SOURCE_KEY

    lineage = (schema.metadata or {}).get(FIRST_IN_HOSP_SOURCE_KEY)
    try:
        receipt = json.loads(lineage) if lineage else None
    except (ValueError, RecursionError):
        raise FirstInHospProducerError("first_in_hosp_worker_receipt_missing") from None
    if not isinstance(receipt, dict) or not receipt:
        raise FirstInHospProducerError("first_in_hosp_worker_receipt_missing")
    return lineage, receipt


class NativeExportPublicationError(ValueError):
    """A native-v2 extraction could not be published.

    Raised after the worker files this extraction wrote have been moved out of
    the output folder, so the folder never holds uncanonicalised module files
    (raw source id column, unclipped rows, internal columns) without a root
    manifest.  ``quarantine`` names where they went.  2026-11-04 extraction
    audit round 4, R4-004.
    """

    reason_code = "native_export_v2_publication_failed"

    def __init__(self, message: str, *, quarantine: Optional[str]):
        super().__init__(message)
        self.quarantine = quarantine


class NativeExportTimeBoundsDependencyError(NativeExportPublicationError):
    """Longitudinal native-v2 publication needs valid ICU length of stay."""

    reason_code = "native_export_time_bounds_dependency_missing"
    dependency_module = "outcome"

    def __init__(self, message: str):
        super().__init__(message, quarantine=None)


_UNPUBLISHED_DIRNAME = ".easyicu-unpublished"


def _output_entries(output_dir: str) -> Dict[str, float]:
    """Top-level visible entries and their mtimes, before an extraction."""
    entries: Dict[str, float] = {}
    for entry in os.scandir(output_dir):
        if not entry.name.startswith("."):
            entries[entry.name] = entry.stat(follow_symlinks=False).st_mtime
    return entries


def _quarantine_unpublished_outputs(
    output_dir: str, before: Mapping[str, float], cause: BaseException
) -> Optional[str]:
    """Move entries this extraction created or rewrote out of ``output_dir``.

    Hidden runtime folders (``.easyicu-failures`` and the quarantine itself)
    stay where their owners read them.  Returns the quarantine path, or None
    when the extraction left nothing to move.
    """
    import json
    from datetime import datetime, timezone

    moved = [
        name for name, mtime in _output_entries(output_dir).items()
        if name not in before or mtime != before[name]
    ]
    if not moved:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = Path(output_dir) / _UNPUBLISHED_DIRNAME / stamp
    target.mkdir(parents=True, exist_ok=False)
    for name in sorted(moved):
        os.replace(Path(output_dir) / name, target / name)
    (target / "_publication_failed.json").write_text(
        json.dumps(
            {
                "reason_code": NativeExportPublicationError.reason_code,
                "error_type": type(cause).__name__,
                "error": str(cause),
                "moved": sorted(moved),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(target)


def _keeps_storage_evidence(function):
    """A failed extraction keeps its storage evidence and cleans up its run log.

    ``extract_database`` points ``EASYICU_SCAN_FALLBACK_LOG`` at its own run
    log and, on success, restores it and removes the log itself. When it
    raises while that log is still active, the same exception object
    propagates unchanged; an ``Exception`` first gets ``storage_evidence``
    ({storage_consumed, storage_fallbacks} as read from the log, or
    {"error": "<type>: <reason>"} if the log cannot be read). The variable is
    restored and the log removed on any exit (D10D-CONSUMED-DELIVERY).
    """
    import functools

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        from ..storage_layout import (
            SCAN_FALLBACK_LOG_ENV, read_consumed_log, read_scan_fallback_log,
        )

        previous = os.environ.get(SCAN_FALLBACK_LOG_ENV)
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            run_log = os.environ.get(SCAN_FALLBACK_LOG_ENV)
            if run_log and run_log != previous and not hasattr(exc, "storage_evidence"):
                try:
                    evidence = {
                        "storage_consumed": [dict(e) for e in read_consumed_log(run_log)],
                        "storage_fallbacks": list(read_scan_fallback_log(run_log)),
                    }
                except (OSError, ValueError, TypeError) as read_error:
                    evidence = {"error": f"{type(read_error).__name__}: storage_run_log_unreadable"}
                try:
                    exc.storage_evidence = evidence
                except AttributeError:  # an exception type that takes no attributes
                    pass
            raise
        finally:
            run_log = os.environ.get(SCAN_FALLBACK_LOG_ENV)
            if run_log != previous:  # still the run's own log: it never got to clean up
                if previous is None:
                    os.environ.pop(SCAN_FALLBACK_LOG_ENV, None)
                else:
                    os.environ[SCAN_FALLBACK_LOG_ENV] = previous
                if run_log:
                    try:
                        os.unlink(run_log)
                    except OSError:  # never masks the exception being raised
                        pass

    return wrapper

def _extract_pinned_thesis_support(
    database, modules, pinned_inputs, patient_ids, output_dir, native_export_v2, frozen_release_parameter,
):
    """Produce the pinned support modules without raw-table discovery or workers."""
    import json

    from ..concept.thesis_support import (
        PINNED_SUPPORT_MODULES, PinnedInputError, load_thesis_support, normalize_pinned_database, pinned_stay_ids,
        validate_frozen_release_parameter, validate_pinned_inputs, validate_shared_pinned_inputs,
    )

    database = normalize_pinned_database(database)
    selected = list(dict.fromkeys(pinned_inputs if modules is None else modules))
    if (not selected or set(selected) - PINNED_SUPPORT_MODULES
            or set(pinned_inputs) - set(selected)):
        raise PinnedInputError("pinned_module_not_allowed")
    declarations = {module: tuple(pinned_inputs.get(module, ())) for module in selected}
    for module, entries in declarations.items():
        validate_pinned_inputs(module, database, entries)
    imv_module = "imv_recorded_compat"
    if frozen_release_parameter is not None:
        if imv_module not in declarations:
            raise PinnedInputError("frozen_release_parameter_not_allowed")
        validate_frozen_release_parameter(imv_module, database, frozen_release_parameter)
    validate_shared_pinned_inputs(declarations)
    cohort = pinned_stay_ids(database, patient_ids)
    if native_export_v2 and output_dir is None:
        raise ValueError("native_export_v2 requires output_dir")

    frames = {
        module: load_thesis_support(
            module=module, database=database, patient_ids=cohort, pinned_inputs=entries,
            frozen_release_parameter=frozen_release_parameter if module == imv_module else None,
        )
        for module, entries in declarations.items()
    }
    sizes = [frame.attrs["pinned_cohort_size"] for frame in frames.values() if "pinned_cohort_size" in frame.attrs]
    bounded_stays = sizes[0] if sizes else None
    result = {
        "database": database,
        "num_patients": len(cohort) if cohort is not None else (bounded_stays or 0),
        "pinned_outcome_stays": bounded_stays,
        "modules": {},
        "output_dir": str(output_dir) if output_dir is not None else None,
    }
    for module, frame in frames.items():
        result["modules"][module] = {
            "concepts": {module: frame}, "rows": len(frame), "errors": [],
            "thesis_support": frame.attrs["thesis_support"],
        }
    if output_dir is None:
        return result

    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError("pinned thesis support requires an empty output directory")
    marker = begin_native_export(root)
    # A writer can finish between the empty-directory check and our claim.
    if any(entry != marker for entry in root.iterdir()):
        marker.unlink()
        raise ValueError("pinned thesis support requires an empty output directory")
    try:
        for module, frame in frames.items():
            path = root / f"{module}.parquet"
            frame.to_parquet(path, index=False)
            fields = frame.attrs["available_fields"]
            saved = {module: {"concepts": fields, "path": str(path)}} if fields else {}
            (root / f"{module}.manifest.json").write_text(
                json.dumps({
                    "module": module, "saved": saved, "pinned_thesis_support": frame.attrs["thesis_support"],
                }),
                encoding="utf-8",
            )
            result["modules"][module]["concepts"] = {
                field: {"path": str(path), "rows": len(frame)} for field in fields
            }
        if native_export_v2 is not False:
            result["native_export_v2"] = _publish_native_export_v2(
                database=database, data_path="", output_dir=str(root), modules=selected,
                max_patients=None, result=result,
            )
            finish_native_export(root)
        else:
            marker.unlink()
    except Exception as exc:
        _quarantine_unpublished_outputs(str(root), {}, exc)
        raise
    return result


@_keeps_storage_evidence
def extract_database(
    database: str,
    data_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    modules: Optional[List[str]] = None,
    patient_ids: Optional[Union[List, Dict]] = None,
    max_patients: Optional[int] = None,
    batch_size: Optional[int] = None,
    group_modules: bool = True,
    native_export_v2: Optional[bool] = None,
    stream_output_batches: Optional[bool] = None,
    verbose: bool = True,
    adaptive_stream_batches: Optional[bool] = None,
    resource_budget_mb: Optional[float] = None,
    module_batch_sizes: Optional[Mapping[str, int]] = None,
    max_workers: Optional[int] = None,
    subhour_concepts: Optional[Mapping[str, Sequence[str]]] = None,
    *,
    pinned_inputs: Mapping[str, Sequence[PinnedModuleInput]] | None = None,
    frozen_release_parameter: FrozenReleaseParameter | None = None,
    resource_budget_provenance: ExtractionMemoryBudget | None = None,
    stop_bound: bool = False,
) -> Dict:
    """按 20 个模块分组、子进程隔离地提取整个数据库的全部特征。

    ★ 这是全量特征提取的推荐入口。 不要为了提取全量特征自己写
    `load_concepts` 循环——尤其不要按单概念或小批 patient_ids 循环，那会让
    共享源表(chartevents/labevents…)被反复重读，慢上数倍。

    工作原理与性能：
      * 概念按 20 个模块分组(EXTRACT_MODULE_ORDER)，每个模块一次性
        load_concepts(模块全部概念)，共享源表只扫一次。
      * 共享同族源表的模块进一步合并为分组(_EXTRACT_MODULE_GROUP_AFFINITY)，
        每组一个子进程，共享加载器。跨调用缓存需设置 EASYICU_EXTRACTION_KEEP_CACHE=1，且受
        EASYICU_CACHE_BUDGET_MB 字节预算约束（默认物理内存的 25%）；
        固定预算同时限制线程、缓冲区和缓存；运行时硬上限仍需外部监控。
      * 每组在独立子进程中运行，组退出后 OS 完整回收内存（含 pymalloc
        arena 碎片），主进程 RSS 几乎不增长。group_modules=False 或环境变量
        EASYICU_EXTRACT_GROUPING=0 退回每模块一个子进程的旧行为。
      * 自动策略以最快为目标：若所选模块已有全队列实测，且当前可用内存可容纳
        实测进程树峰值 + 10% 余量，则直接 one-shot；内存不足才按患者分批并返回
        结构化提醒。未实测的 MIMIC-III、MIMIC-IV 和 AUMC 模块组继续使用 24 GiB
        保护线。默认固定执行模块计划，不根据服务器空闲内存自动扩大后续批次。
      * 参考实测：MIMIC-III 全量 about 61,530 stays 的 SOFA-2 六分量 ~6 分钟。

    Args:
        database: 数据库类型 ('miiv', 'eicu', 'aumc', 'hirid', 'mimic', 'sic')
        data_path: 数据路径（None 则按数据库名自动解析）
        output_dir: 输出目录（None 则不写文件，仅返回 dict）
        modules: 要提取的模块列表（None = 全部 20 个模块）
        subhour_concepts: 可选的分钟级信号筛选。键必须是显式选择的分钟级模块，
            值必须是该数据库覆盖的信号列表。未列出的分钟级模块使用该库的覆盖范围。
        patient_ids: 患者 ID 列表或 dict（None = 全部患者）
        max_patients: 限制患者数量（与 patient_ids 互斥）
        batch_size: 模块内患者分批大小。None(默认) = 优先采用所选模块的实测
            one-shot 路径；内存不足才分批。已登记批次按固定计划执行；未实测
            模块保留保守保护线。仅在需要覆盖默认策略时显式传值。
        module_batch_sizes: 可选的逐模块批量覆盖。键必须是本次选择的模块，值为
            正整数；它比 ``batch_size`` 更具体，未列出的模块继续使用全局值或
            自动计划。适用于同一数据库中少数高膨胀模块的已测内存边界。
        max_workers: 显式 CPU worker 上限；优先于 EASYICU_PARALLEL_MAX_WORKERS，
            固定内存预算只可进一步降低此上限，不能提高它。
        pinned_inputs: D0 file bindings keyed by thesis support module. This mode
            accepts explicit stay IDs and uses the pinned module files in place of data_path.
        group_modules: True(默认) = 自动选择：内存充足的服务器将共享源表的
            模块合并为分组子进程；≤24GB 主机或 ≤4GB 显式缓存预算自动切换
            为每模块一个隔离子进程。False = 始终逐模块隔离。可用
            EASYICU_EXTRACT_GROUPING=1/0 强制覆盖。
        native_export_v2: 输出到磁盘时默认启用；基于刚写出的 parquet 建立
            跨库统一 schema 与 typed metadata sidecar，不会重读原始表。传
            False 可显式保留旧版未封装输出。若任何模块或 metadata 绑定失败，
            不会发布根 ``_manifest.json``。
        stream_output_batches: None 自动在有 output_dir 的分批提取中启用流式
            写出；True 将患者批次直接追加写入模块 parquet，不在
            worker 内合并整模块 DataFrame。用于本地磁盘/内存受限且输出位于
            外置盘的完整导出；会牺牲部分源表复用以换取稳定的峰值内存。
        verbose: 是否打印进度
        adaptive_stream_batches: None/False 固定执行资源计划。True 仅供没有显式
            resource_budget_mb 的自适应试验；固定预算禁止运行中增批。
        resource_budget_mb: Memory budget in MiB. By default, extraction uses 75%
            of effective total memory (cgroup limit or host RAM), with a
            process-tree RSS guard. Override it with this
            argument, the CLI's --memory-budget-mb, or the app's advanced
            extraction memory setting. Explicit adaptive streaming uses the
            experimental available-memory planner and cannot take a fixed budget.
        stop_bound: Apply stop-bound batch sizing and execution limits to every
            selected module. Qualifying prior RSS stops also activate this policy.

    Note:
        提取 worker 在所有平台均使用 ``spawn`` 以隔离 Arrow/DuckDB 原生状态。
        从独立 Python 脚本调用本函数时，应和 Windows 的 multiprocessing
        要求一样，把入口放在 ``if __name__ == "__main__":`` 保护中。

    Returns:
        dict: {
            'database': str,
            'num_patients': int,
            'modules': {module_name: {'concepts': {name: DataFrame}, 'elapsed': float, 'errors': list}},
            'total_elapsed': float,
            'output_dir': str or None,
        }
        ``resource_execution_limits`` is the run default for the effective limits in ``module_execution_limits``.

    Examples:
        >>> # 提取 AUMC 全部特征到目录
        >>> result = extract_database('aumc', output_dir='/tmp/aumc_export')
        >>> print(f"共 {result['num_patients']} 患者, {result['total_elapsed']:.0f}s")

        >>> # 仅提取 vitals 和 demographics，返回 DataFrame
        >>> result = extract_database('miiv', modules=['vitals', 'demographics'])
        >>> hr_df = result['modules']['vitals']['concepts']['hr']
    """
    from ..concept.thesis_support import PINNED_SUPPORT_MODULES, has_frozen_first_in_hosp

    pinned_only = bool(modules) and set(modules) <= PINNED_SUPPORT_MODULES
    if pinned_inputs is not None or pinned_only or frozen_release_parameter is not None:
        if (pinned_inputs is not None or frozen_release_parameter is not None) and (
            data_path is not None or max_patients is not None
        ):
            raise ValueError("pinned thesis support uses pinned inputs and explicit stay IDs")
        return _extract_pinned_thesis_support(
            database, modules, pinned_inputs or {}, patient_ids, output_dir, native_export_v2, frozen_release_parameter,
        )

    import multiprocessing as mp
    import tempfile
    import json
    import time
    import shutil

    from ..runtime.memory_manager import get_rss_mb
    from ..storage_layout import (
        SCAN_FALLBACK_LOG_ENV,
        read_scan_fallback_log,
        read_table_read_log,
        table_layout_receipt,
    )

    t_start = time.time()
    run_wall_start = time.monotonic()
    run_cpu_start = _process_tree_cpu_seconds()
    if (database.removesuffix("_demo") == "miiv" and patient_ids is None
            and (THESIS_SUPPORT_MODULES.keys() - {FIRST_IN_HOSP_FROZEN}) & set(modules or ())):
        raise ValueError("MIIV thesis support requires an explicit allowed stay cohort")
    absence_only = False
    if modules and set(modules) == {FIRST_IN_HOSP_FROZEN}:
        absence_only = not has_frozen_first_in_hosp(database)
    # The primary gate precedes cohort discovery, workers and ledger acceptance.
    from ..datasource import storage_source

    publication_closure = None
    if absence_only:
        if data_path is not None and output_dir is not None:
            source_root, output_root = Path(data_path).resolve(), Path(output_dir).resolve()
            if source_root.is_relative_to(output_root) or output_root.is_relative_to(source_root):
                raise ValueError("first_in_hosp_frozen: input and output directories overlap")
    else:
        if data_path is None:
            data_path = _get_default_db_path(database)
            if data_path is None:
                data_path = get_default_data_path(database)
        publication_closure = storage_source(
            database, data_path,
            publication_excluded_paths=_extraction_output_paths(output_dir),
        ).seal_publication_closure
    # Storage fallbacks (a corrupt bucket cache bypassed for its flat source,
    # an unmanifested or CSV read) from this process and its workers become
    # receipt facts: result["storage_fallbacks"] and the publication record.
    _fallback_handle, scan_fallback_log = tempfile.mkstemp(
        prefix="easyicu_scan_fallbacks_", suffix=".jsonl"
    )
    os.close(_fallback_handle)
    previous_fallback_log = os.environ.get(SCAN_FALLBACK_LOG_ENV)
    os.environ[SCAN_FALLBACK_LOG_ENV] = scan_fallback_log

    # Resolve the requested module scope before memory planning.  The old
    # database-only guard could not distinguish a 1.66-GiB blood_gas request
    # from an unmeasured 20-module request, which caused needless batching.
    if modules is None:
        modules = list(EXTRACT_MODULE_ORDER)
    else:
        modules = list(modules)
        for module in modules:
            if module not in EXTRACT_MODULES:
                raise ValueError(
                    f"未知模块 '{module}'，可选: {list(EXTRACT_MODULES.keys())}"
                )
    if not modules:
        raise ValueError("modules must not be empty")
    minute_modules = [module for module in modules if module in SUBHOUR_MODULE_INTERVALS]
    minute_projection = {}
    if subhour_concepts is not None and set(subhour_concepts) - set(minute_modules):
        raise SubhourSelectionError(
            "subhour_signal_selection_invalid",
            "Signal projections require explicitly selected minute-resolution modules.",
        )
    if minute_modules:
        coverage = subhour_module_coverage(database)
        for module in minute_modules:
            requested = (subhour_concepts or {}).get(module)
            selected = select_subhour_concepts(module, database, coverage[module], requested)
            if subhour_concepts is not None:
                minute_projection[module] = selected
    normalized_module_batch_sizes = dict(module_batch_sizes or {})
    unknown_module_batch_sizes = sorted(
        set(normalized_module_batch_sizes) - set(modules)
    )
    if unknown_module_batch_sizes:
        raise ValueError(
            "module_batch_sizes names unselected modules: "
            f"{unknown_module_batch_sizes}"
        )
    for module, value in normalized_module_batch_sizes.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"module_batch_sizes[{module!r}] must be a positive integer"
            )
    data_path = str(data_path or "") if absence_only else str(data_path)

    # Resolve support-export selectors before the planner splits a single stay-key cohort.
    support_stay_binding = None
    if absence_only:
        id_col = DATABASE_ID_CONFIG[database]["id_col"]
        all_ids = []
        patient_ids_filter = {id_col: all_ids}
    elif patient_ids is None:
        all_ids, id_col = _get_all_patient_ids(data_path, database, max_patients)
        if not all_ids:
            raise ValueError(
                f"无法获取 {database} 的患者ID，请检查 data_path: {data_path}"
            )
        patient_ids_filter = {id_col: all_ids}
    elif PAO2_ARTERIAL_HOURLY_MIN in modules or SUPPORT_MODULE_FIELDS.keys() & set(modules):
        from ..concept.support_exports import select_support_cohort
        from ..storage_binding import binding_unit, child_binding

        with binding_unit():
            patient_ids_filter = select_support_cohort(database, data_path, patient_ids)
            support_stay_binding = child_binding(storage_source(database, data_path))
        id_col, all_ids = next(iter(patient_ids_filter.items()))
    else:
        patient_ids_filter = _normalize_patient_ids_for_db(database, patient_ids)
        id_col = list(patient_ids_filter.keys())[0]
        all_ids = list(patient_ids_filter.values())[0]

    num_patients = len(all_ids)

    # The resource plan is the single policy used by API, launcher, and Web.
    # Automatic batching is a last-resort degradation, never the default for a
    # measured module that fits currently available memory.
    if adaptive_stream_batches and stream_output_batches is False:
        raise ValueError("adaptive_stream_batches requires stream_output_batches=True")
    if adaptive_stream_batches and (resource_budget_mb is not None or stop_bound):
        raise ValueError(
            "adaptive_stream_batches cannot override a fixed resource_budget_mb; "
            "use adaptive_stream_batches=False to execute the reviewed batch plan"
        )

    explicit_budget = resource_budget_mb is not None
    budget_provenance = resource_budget_provenance
    if resource_budget_mb is None and not adaptive_stream_batches:
        budget_provenance = resolve_extraction_memory_budget()
        resource_budget_mb = budget_provenance.budget_mb
    elif budget_provenance is not None and budget_provenance.budget_mb != resource_budget_mb:
        raise ValueError("resource_budget_provenance must describe resource_budget_mb")
    automatic_batch = batch_size is None
    requested_batch_size = batch_size
    if resource_budget_mb is not None and float(resource_budget_mb) <= 0:
        raise ValueError("resource_budget_mb must be positive")
    if budget_provenance is not None:
        planning_available_mb = budget_provenance.planning_available_mb
    else:
        planning_available_mb = (
            _available_memory_mb() if resource_budget_mb is None else float(resource_budget_mb)
        )
    resource_execution_limits = None
    rss_guard_threshold_mb = _rss_threshold(resource_budget_mb)
    if resource_budget_mb is not None:
        resource_execution_limits = _resource_budget_execution_limits(resource_budget_mb, max_workers=max_workers)
    elif max_workers is not None:
        resource_execution_limits = _cpu_execution_limits(max(1, int(max_workers)), max_workers=max_workers)
    resource_plan = plan_extraction_resources(
        database,
        modules,
        num_patients,
        batch_size,
        available_memory_mb=planning_available_mb,
        stop_bound=stop_bound,
    )
    batch_size = resource_plan.batch_size
    module_resource_plans = plan_module_extraction_resources(
        database,
        modules,
        num_patients,
        requested_batch_size,
        available_memory_mb=planning_available_mb,
        module_batch_sizes=normalized_module_batch_sizes,
        stop_bound=stop_bound,
    )
    if native_export_v2 is None:
        native_export_v2 = output_dir is not None
    server_plans = {}
    if (
        native_export_v2 and output_dir is not None and rss_guard_threshold_mb is not None
        and stream_output_batches is not False and not adaptive_stream_batches
        and automatic_batch and num_patients
        and os.environ.get("EASYICU_MP_START_METHOD", "spawn").strip().lower() == "spawn"
    ):
        from ..runtime.parallel_config import get_parallel_config

        config = get_parallel_config()
        worker_limit = (
            _execution_env_cap("EASYICU_PARALLEL_MAX_WORKERS", config.cpu_count)
            if max_workers is None else max(1, int(max_workers))
        )
        for module, plan in module_resource_plans.items():
            if module in normalized_module_batch_sizes or not _requires_isolated_stream_batch(database, module):
                continue
            module_stop_bound = stop_bound or _stop_bound_execution(
                database, (module,), num_patients, resource_budget_mb,
            )
            plan, concurrency = _plan_server_stream_batches(
                database, module, num_patients, plan,
                tier=config.performance_tier, usable_cores=config.cpu_count, worker_limit=worker_limit,
                threshold_mb=_rss_threshold(resource_budget_mb, stop_bound=module_stop_bound),
            )
            if concurrency is not None:
                module_resource_plans[module] = plan
                server_plans[module] = concurrency
        if len(modules) == 1 and modules[0] in server_plans:
            resource_plan = module_resource_plans[modules[0]]
            batch_size = resource_plan.batch_size
    has_patient_batches = any(
        plan.mode != "one_shot" for plan in module_resource_plans.values()
    )
    # A memory-killed one-shot may fall back to streamed batches unless the
    # caller asked for in-memory output or forbade streaming outright.
    oom_stream_fallback_allowed = (
        output_dir is not None and stream_output_batches is not False
    )
    if stream_output_batches is None:
        stream_output_batches = output_dir is not None and has_patient_batches
    if adaptive_stream_batches and not stream_output_batches:
        raise ValueError("adaptive_stream_batches requires stream_output_batches=True")
    if (explicit_budget or stop_bound) and has_patient_batches and (
        output_dir is None or not stream_output_batches
    ):
        raise ValueError(
            "A fixed resource budget with patient batches requires an output_dir "
            "and stream_output_batches=True; collecting the complete module in "
            "memory is outside the measured streaming contract"
        )
    # A mixed request must not force light modules through the strictest
    # module's batches.  Each module was profiled in an isolated process, so
    # automatic release execution uses that same per-module unit of planning.
    # Grouped execution remains available only when every selected module has
    # the same safe one-shot mode.
    any_streamed_module = bool(stream_output_batches) and any(
        plan.mode != "one_shot" for plan in module_resource_plans.values()
    )
    if (automatic_batch or normalized_module_batch_sizes) and (
        any_streamed_module
        or len({plan.batch_size for plan in module_resource_plans.values()}) > 1
    ):
        group_modules = False
    _adaptive_stream_batches = bool(stream_output_batches and adaptive_stream_batches)
    _auto_one_shot = all(
        plan.mode == "one_shot" for plan in module_resource_plans.values()
    )

    # 创建输出目录
    if output_dir is not None:
        output_dir = str(output_dir)
        os.makedirs(output_dir, exist_ok=True)
    if native_export_v2 and output_dir is None:
        raise ValueError("native_export_v2 requires output_dir")
    if native_export_v2 and output_dir is not None:
        native_manifest = Path(output_dir) / "_manifest.json"
        if native_manifest.exists() or native_manifest.is_symlink():
            raise ValueError(
                "native_export_v2 refuses an existing root _manifest.json; "
                "use a fresh output directory"
            )
        entries_before_extraction = _output_entries(output_dir)
        # Raw module outputs land in output_dir before publication canonicalises
        # them; the marker keeps an interrupted run from looking finished. It is
        # created after the snapshot so a publication-failure quarantine moves it
        # together with the unpublished files. A stale marker is refused.
        begin_native_export(output_dir)

    if verbose:
        rss = get_rss_mb()
        print(f"{'=' * 60}")
        print(f"📊 extract_database: {database}")
        print(f"   患者数: {num_patients:,}, 模块数: {len(modules)}")
        if _auto_one_shot:
            batch_description = "全部模块一次性（逐模块隔离）"
        elif automatic_batch:
            batch_description = "按模块实测策略（一次性/最少安全批次）"
        elif normalized_module_batch_sizes:
            overrides = ", ".join(
                f"{module}={size}"
                for module, size in sorted(normalized_module_batch_sizes.items())
            )
            batch_description = f"batch_size={batch_size}; 模块覆盖: {overrides}"
        else:
            batch_description = f"batch_size={batch_size}"
        print(f"   批策略: {batch_description}")
        if resource_budget_mb is not None:
            print(f"   资源合同: {planning_available_mb:.0f} MiB")
        if resource_plan.advisory_zh:
            print(f"   ⚠️  {resource_plan.advisory_zh}")
        print(f"   RSS: {rss:.0f}MB, 输出: {output_dir or '仅内存'}")
        print(f"{'=' * 60}")

    result = {
        "database": database,
        "seal_publication_closure": publication_closure,
        "num_patients": num_patients,
        "batch_size": batch_size,
        "adaptive_stream_batches": _adaptive_stream_batches,
        "keep_cache": _extraction_keep_cache_enabled(),
        "stream_retry_history": [],
        "stream_output_batches": any_streamed_module,
        "resource_plan": resource_plan.to_dict(),
        "module_resource_plans": {
            module: plan.to_dict()
            for module, plan in module_resource_plans.items()
        },
        "module_batch_size_overrides": dict(normalized_module_batch_sizes),
        "resource_budget_mb": round(
            planning_available_mb if resource_budget_mb is None else float(resource_budget_mb), 1,
        ),
        **({"resource_budget": budget_provenance.to_manifest_dict()} if budget_provenance else {}),
        "resource_execution_limits": resource_execution_limits,
        "resource_execution_limits_scope": "run_default",
        "modules": {},
        "worker_failures": [],
        "total_elapsed": 0,
        "output_dir": output_dir,
    }
    if rss_guard_threshold_mb is not None:
        result["rss_guard"] = {}

    # 分离普通模块和特殊模块
    normal_modules = [m for m in modules if m not in _SPECIAL_CONCEPT_MODULES]
    special_modules = [m for m in modules if m in _SPECIAL_CONCEPT_MODULES]

    # Always start extraction from a clean interpreter.  Forking after Arrow or
    # DuckDB conversion can inherit allocator/thread-pool state and stale
    # loader caches from the parent.  The environment override remains for
    # controlled expert benchmarks.
    mp_ctx = _get_extraction_mp_context(mp)

    # ---- 模块分组：组内共享源表扫描（keep_cache），组间子进程隔离 ----
    if rss_guard_threshold_mb is not None:
        group_flag, group_reason = False, "fixed_resource_budget"
    else:
        group_flag, group_reason = _resolve_extraction_grouping(
            group_modules, any_streamed_module
        )

    groups = _group_modules_for_extraction(normal_modules, special_modules, group_flag)
    # The run's source binding, opened here with the stay-origin table
    # pinned: every group worker (and its isolated batch children) verifies
    # against it and extends it as it resolves tables.
    from ..storage_binding import child_binding
    from ..datasource import storage_source

    run_stay_binding = support_stay_binding or (
        child_binding(storage_source(database, data_path)) if data_path and not absence_only else None
    )
    if (automatic_batch or normalized_module_batch_sizes or rss_guard_threshold_mb is not None) and not group_flag:
        # The legacy ungrouped shape kept both Sepsis-3 modules in one worker.
        # Their measured policies differ on eICU (SOFA-1 is 67k, SOFA-2 is
        # one-shot), so split them only for automatic isolated execution.
        isolated_groups = []
        for group in groups:
            if group["modules"]:
                isolated_groups.append(
                    {"modules": list(group["modules"]), "special": []}
                )
            isolated_groups.extend(
                {"modules": [], "special": [special]}
                for special in group["special"]
            )
        groups = isolated_groups
    for group in groups:
        group_modules_for_plan = [*group["modules"], *group["special"]]
        group_requested_batch_size = requested_batch_size
        if len(group_modules_for_plan) == 1:
            group_requested_batch_size = normalized_module_batch_sizes.get(
                group_modules_for_plan[0], group_requested_batch_size
            )
        if len(group_modules_for_plan) == 1 and group_modules_for_plan[0] in server_plans:
            group_plan = module_resource_plans[group_modules_for_plan[0]]
            group["_batch_workers"] = server_plans[group_modules_for_plan[0]]["workers"]
        else:
            group_plan = plan_extraction_resources(
                database,
                group_modules_for_plan,
                num_patients,
                group_requested_batch_size,
                available_memory_mb=planning_available_mb,
                stop_bound=stop_bound,
            )
        group["_batch_size"] = group_plan.batch_size
        group["_resource_plan"] = group_plan.to_dict()
        group["_stream_output_batches"] = bool(stream_output_batches) and (
            not automatic_batch or group_plan.mode != "one_shot"
        )
        group["_adaptive_stream_batches"] = bool(
            group["_stream_output_batches"] and _adaptive_stream_batches
        )

    if verbose and group_flag:
        print(
            f"   分组: {len(groups)} 组（组内共享源表扫描；"
            f"EASYICU_EXTRACT_GROUPING=0 或 group_modules=False 关闭）"
        )
    elif verbose:
        print(f"   分组: 关闭（逐模块进程隔离；reason={group_reason}）")

    n_units_total = len(normal_modules) + len(special_modules)
    units_done = 0
    dependency_failures = {}
    rss_downgrades = {module: [] for module in modules}
    rss_observations = {module: [] for module in modules}
    server_cpu_usage = {module: [] for module in server_plans}
    stop_bound_modules = {
        module for module in modules
        if stop_bound or _stop_bound_execution(database, (module,), num_patients, resource_budget_mb)
    }
    stop_bound_limits = (
        _resource_budget_execution_limits(resource_budget_mb, max_workers=max_workers, stop_bound=True)
        if stop_bound_modules else None
    )

    def _guard_threshold(module: str) -> Optional[float]:
        if module in stop_bound_modules:
            return _rss_threshold(resource_budget_mb, stop_bound=True)
        return rss_guard_threshold_mb

    def _rss_guard_receipt(module: str, size: int, executed: int, planned: int) -> Dict:
        observations = rss_observations[module]
        peak_sample = max(
            observations, key=lambda sample: sample.get("process_tree_peak_rss_mb", 0), default={},
        )
        receipt = dict(peak_sample)
        for field in ("rss_sample_ms", "effective_poll_ms"):
            maximum = max((sample.get(field, 0.0) for sample in observations), default=0.0)
            if maximum:
                receipt[field] = maximum
        concurrency = dict(server_plans.get(module, {}))
        if concurrency:
            samples = server_cpu_usage[module]
            concurrency["observed_concurrency"] = (
                round(sum(cpu for cpu, _ in samples) / sum(wall for _, wall in samples), 1)
                if samples else None
            )
        return {
            **receipt,
            **concurrency,
            "measured_tree": _RSS_MEASURED_TREE,
            "threshold_mb": _guard_threshold(module),
            "guard_code": _RSS_DOWNGRADE_REASON if rss_downgrades[module] else "resource_budget_rss_monitored",
            "resource_execution_limits": _module_execution_limits(module),
            "downgrades": rss_downgrades[module],
            "final_batch_size": size,
            "executed_batch_count": executed,
            "planned_batch_count": planned,
        }

    def _module_execution_limits(module: str):
        return stop_bound_limits if module in stop_bound_modules else resource_execution_limits

    def _record_rss_guard(module, mod_result, output_manifest, size, executed, planned) -> None:
        if rss_guard_threshold_mb is not None:
            receipt = _rss_guard_receipt(module, size, executed, planned)
            result["rss_guard"][module] = mod_result["rss_guard"] = output_manifest["rss_guard"] = receipt

    def _refuse_extraction(exc):
        if native_export_v2:
            exc.quarantine = _quarantine_unpublished_outputs(output_dir, entries_before_extraction, exc)
        raise exc

    def _collect_module_result(tmp_mod_dir: str, mod_name: str, size: int, streamed: bool) -> Dict:
        """读回单个模块 worker 的 manifest + parquet 输出。"""
        requires_first_in_hosp_output = mod_name == FIRST_IN_HOSP_FROZEN and has_frozen_first_in_hosp(database)
        mod_result = {
            "concepts": {},
            "rows": 0,
            "elapsed": 0.0,
            "errors": [],
            "warnings": [],
            "bounds": {},
            "peak_rss_mb": 0.0,
            "peak_working_set_mb": 0.0,
            "stream_batches": [],
            "merge_empty_index_filled": [],
            "batch_process_isolation": False,
            "deferred_batch_merge": False,
        }
        manifest_path = os.path.join(tmp_mod_dir, "_manifest.json")
        if not os.path.exists(manifest_path):
            if requires_first_in_hosp_output:
                raise FirstInHospProducerError("first_in_hosp_worker_file_missing")
            mod_result["errors"] = [
                f"{mod_name}: worker produced no manifest (process may have died)"
            ]
            dependency_failures[mod_name] = "sepsis_dependency_manifest_missing"
            return mod_result
        with open(manifest_path) as f:
            manifest = json.load(f)
        mod_result["errors"] = manifest.get("errors", [])
        if mod_result["errors"]:
            dependency_failures[mod_name] = "sepsis_dependency_module_failed"
        # Typed (set from the exception type), for drivers that retry smaller.
        mod_result["memory_exhausted"] = manifest.get("memory_exhausted") is True
        mod_result["warnings"] = manifest.get("warnings", [])
        mod_result["elapsed"] = manifest.get("elapsed_sec", 0.0)
        mod_result["peak_rss_mb"] = manifest.get("peak_rss_mb", 0.0)
        mod_result["peak_working_set_mb"] = manifest.get(
            "peak_working_set_mb",
            0.0,
        )
        mod_result["stream_batches"] = manifest.get("stream_batches", [])
        mod_result["source_bounds"] = dict(manifest.get("source_bounds") or {})
        mod_result["merge_empty_index_filled"] = list(
            manifest.get("merge_empty_index_filled") or []
        )
        mod_result["batch_process_isolation"] = manifest.get(
            "batch_process_isolation",
            False,
        )
        mod_result["deferred_batch_merge"] = manifest.get("deferred_batch_merge", False)
        # The worker's resume events and typed stream failure travel to the
        # module result, its published manifest and the release receipt; the
        # batch-level retries join the run's retry history (D3-LEDGER).
        mod_result["stream_resume_events"] = list(manifest.get("stream_resume_events") or [])
        mod_result["storage_unavailable"] = list(manifest.get("storage_unavailable") or [])
        if "event_receipt" in manifest:
            mod_result["event_receipt"] = dict(manifest["event_receipt"])
        if manifest.get("stream_failure") is not None:
            mod_result["stream_failure"] = dict(manifest["stream_failure"])
        result["stream_retry_history"].extend(
            _isolated_batch_retry_history(mod_name, mod_result["stream_resume_events"])
        )
        output_manifest = {
            "module": mod_name,
            "saved": {},
            "errors": mod_result["errors"],
            "warnings": mod_result["warnings"],
            "storage_unavailable": mod_result["storage_unavailable"],
            "bounds": mod_result["bounds"],
            # Counts only: the private per-stay ledger stays in this process.
            "source_bounds": public_bounds(mod_result["source_bounds"]),
            "elapsed_sec": mod_result["elapsed"],
            "start_rss_mb": manifest.get("start_rss_mb", 0.0),
            "peak_rss_mb": mod_result["peak_rss_mb"],
            "peak_working_set_mb": mod_result["peak_working_set_mb"],
            "available_memory_mb_at_start": manifest.get(
                "available_memory_mb_at_start",
                0.0,
            ),
            "stream_batches": mod_result["stream_batches"],
            "merge_empty_index_filled": mod_result["merge_empty_index_filled"],
            "batch_process_isolation": mod_result["batch_process_isolation"],
            "deferred_batch_merge": mod_result["deferred_batch_merge"],
            "stream_resume_events": mod_result["stream_resume_events"],
            **(
                {"stream_failure": mod_result["stream_failure"]}
                if "stream_failure" in mod_result else {}
            ),
            "initial_batch_size": manifest.get("initial_batch_size"),
            "final_planned_batch_size": manifest.get("final_planned_batch_size"),
            "adaptive_batch_growth": manifest.get(
                "adaptive_batch_growth",
                False,
            ),
            "patient_partition_strategy": manifest.get("patient_partition_strategy"),
            "initial_planned_partition_count": manifest.get(
                "initial_planned_partition_count"
            ),
            "resource_plan": module_resource_plans[mod_name].to_dict(),
            "resource_execution_limits": _module_execution_limits(mod_name),
        }
        _record_rss_guard(
            mod_name, mod_result, output_manifest, size,
            len(mod_result["stream_batches"]) if streamed else int(not mod_result["errors"]),
            manifest.get("initial_planned_partition_count") or _partition_count(num_patients, size),
        )
        if manifest.get("typed_absence_reasons"):
            mod_result["typed_absence_reasons"] = dict(manifest["typed_absence_reasons"])
            output_manifest["typed_absence_reasons"] = mod_result["typed_absence_reasons"]
        if not native_export_v2 and output_dir is not None and not mod_result["errors"]:
            # A flat (non-native) export commits each module here: the same
            # classless gate as every publication runs before its file and
            # manifest are written (native-v2 runs it in its publisher).
            _refuse_classless_non_numeric(
                {mod_name: mod_result["source_bounds"]}, database=str(database),
                dictionary=publication_dictionary(str(database)),
            )
        if "event_receipt" in manifest:
            output_manifest["event_receipt"] = dict(manifest["event_receipt"])
        # 每个模块一个宽表 parquet：manifest["saved"] 只有一条（键=模块名），
        # info 里带 concepts（列名清单）+ concept_meta（逐概念 rows/bounds provenance）。
        for _saved_key, info in manifest.get("saved", {}).items():
            pq_path = info.get("path")
            if not pq_path or not os.path.exists(pq_path):
                continue
            module_rows = info.get("rows", 0)
            if mod_name == FIRST_IN_HOSP_FROZEN:
                import pyarrow.parquet as pq

                try:
                    _, receipt = _first_in_hosp_producer_receipt(pq.read_schema(pq_path))
                except FileNotFoundError:
                    raise FirstInHospProducerError("first_in_hosp_worker_file_missing") from None
                mod_result["thesis_support"] = output_manifest["thesis_support"] = receipt
            mod_result["rows"] += module_rows
            concept_meta = info.get("concept_meta", {}) or {}
            concept_names = info.get("concepts") or list(concept_meta.keys())
            # 逐概念 bounds 元数据（provenance）
            for cn, cmeta in concept_meta.items():
                bmeta = _bounds_metadata_from_manifest_info(cmeta)
                if bmeta:
                    mod_result["bounds"][cn] = bmeta
            if output_dir is not None:
                # flat：一个模块一个文件 output_dir/{module}.parquet（不重复 io）
                os.makedirs(output_dir, exist_ok=True)
                dst = os.path.join(output_dir, f"{mod_name}.parquet")
                shutil.move(pq_path, dst)
                module_info = {
                    "path": dst,
                    "rows": module_rows,
                    "concepts": concept_names,
                    "merge_keys": info.get("merge_keys", []),
                    "concept_meta": concept_meta,
                }
                output_manifest["saved"][mod_name] = module_info
                # 逐概念一条（path 都指向该模块宽表），供 summary CSV 保留每概念行数。
                for cn in concept_names:
                    cmeta = concept_meta.get(cn, {})
                    concept_info = {"path": dst, "rows": cmeta.get("rows", module_rows)}
                    for k, v in cmeta.items():
                        if k != "rows":
                            concept_info[k] = v
                    mod_result["concepts"][cn] = concept_info
            else:
                # 无输出目录：读回宽表 DataFrame 到内存（键=模块名）
                mod_result["concepts"][mod_name] = pd.read_parquet(pq_path)
        if mod_name == FIRST_IN_HOSP_FROZEN and "thesis_support" not in output_manifest:
            from ..concept.thesis_support import thesis_support_manifest

            if requires_first_in_hosp_output:
                raise FirstInHospProducerError("first_in_hosp_worker_file_missing")
            mod_result["thesis_support"] = output_manifest["thesis_support"] = thesis_support_manifest(
                mod_name, database, [],
            )
        if output_dir is not None:
            with open(os.path.join(output_dir, f"{mod_name}.manifest.json"), "w") as f:
                json.dump(output_manifest, f)
        return mod_result

    def _count_rows(mod_result: Dict) -> int:
        """Count physical module rows, not rows repeated once per concept."""
        if "rows" in mod_result:
            return int(mod_result["rows"])

        n_rows = 0
        seen_paths = set()
        for v in mod_result["concepts"].values():
            if isinstance(v, dict):
                path = v.get("path")
                if path and path in seen_paths:
                    continue
                if path:
                    seen_paths.add(path)
                n_rows += v.get("rows", 0)
            elif isinstance(v, pd.DataFrame):
                n_rows += len(v)
        return n_rows

    def _collect_special_results(tmp_sp_dir: str, sp_modules: List[str], size: int) -> None:
        """读回特殊模块（Sepsis-3）worker 输出到 result['modules']。"""
        nonlocal units_done
        manifest = None
        manifest_path = os.path.join(tmp_sp_dir, "_manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path) as f:
                manifest = json.load(f)
        sp_elapsed = (manifest or {}).get("elapsed_sec", 0.0)
        for mod_name in sp_modules:
            concepts = EXTRACT_MODULES.get(mod_name, [])
            if manifest is None:
                mod_result = {
                    "concepts": {},
                    "rows": 0,
                    "elapsed": 0.0,
                    "errors": [
                        f"{mod_name}: worker produced no manifest (process may have died)"
                    ],
                    "warnings": [],
                    "bounds": {},
                    "peak_rss_mb": 0.0,
                    "peak_working_set_mb": 0.0,
                }
            else:
                mod_result = {
                    "concepts": {},
                    "rows": 0,
                    "elapsed": sp_elapsed,
                    "errors": manifest.get("errors", []),
                    "warnings": manifest.get("warnings", []),
                    "bounds": {},
                    "peak_rss_mb": manifest.get("peak_rss_mb", 0.0),
                    "peak_working_set_mb": manifest.get(
                        "peak_working_set_mb",
                        0.0,
                    ),
                    # The special stream reads for every special module at once.
                    "storage_unavailable": list(manifest.get("storage_unavailable") or []),
                }
                output_manifest = {
                    "module": mod_name,
                    "saved": {},
                    "errors": mod_result["errors"],
                    "warnings": mod_result["warnings"],
                    "storage_unavailable": mod_result["storage_unavailable"],
                    "bounds": mod_result["bounds"],
                    "elapsed_sec": sp_elapsed,
                    "start_rss_mb": manifest.get("start_rss_mb", 0.0),
                    "peak_rss_mb": manifest.get("peak_rss_mb", 0.0),
                    "peak_working_set_mb": manifest.get(
                        "peak_working_set_mb",
                        0.0,
                    ),
                    "available_memory_mb_at_start": manifest.get(
                        "available_memory_mb_at_start",
                        0.0,
                    ),
                    "batch_size": manifest.get("batch_size"),
                    "batch_count": manifest.get("batch_count"),
                    "patient_partition_strategy": manifest.get(
                        "patient_partition_strategy"
                    ),
                    "initial_planned_partition_count": manifest.get(
                        "initial_planned_partition_count"
                    ),
                    "resource_plan": module_resource_plans[mod_name].to_dict(),
                    "resource_execution_limits": _module_execution_limits(mod_name),
                }
                _record_rss_guard(
                    mod_name, mod_result, output_manifest, manifest.get("batch_size") or size,
                    manifest.get("batch_count", 0),
                    manifest.get("initial_planned_partition_count") or _partition_count(num_patients, size),
                )
                if manifest.get("dependency_staging"):
                    mod_result["dependency_staging"] = manifest["dependency_staging"]
                    output_manifest["dependency_staging"] = manifest["dependency_staging"]
                for c_name in concepts:
                    info = manifest.get("saved", {}).get(c_name)
                    if info and os.path.exists(info["path"]):
                        rows = info.get("rows", 0)
                        mod_result["rows"] += rows
                        meta = _bounds_metadata_from_manifest_info(info)
                        if meta:
                            mod_result["bounds"][c_name] = meta
                        if output_dir is not None:
                            # flat：派生模块（sepsis3_*）每模块单概念，与普通模块
                            # 统一写 output_dir/{module}.parquet，不再嵌套
                            # {module}/{concept}.parquet（否则 17 扁平 + 2 嵌套的
                            # 混合布局违反"每模块一个宽表"契约）。
                            os.makedirs(output_dir, exist_ok=True)
                            dst = os.path.join(output_dir, f"{mod_name}.parquet")
                            shutil.move(info["path"], dst)
                            concept_info = _concept_result_info(dst, info)
                            concept_info["rows"] = rows
                            mod_result["concepts"][c_name] = concept_info
                            output_manifest["saved"][c_name] = concept_info
                        else:
                            df = pd.read_parquet(info["path"])
                            _attach_bounds_metadata(df, info)
                            mod_result["concepts"][c_name] = df
                if output_dir is not None:
                    if mod_name == "sepsis3_sofa1":
                        ref = manifest.get("derivation_contexts", {}).get("sep3_sofa1")
                        if ref is not None:
                            retained = transfer_context(Path(tmp_sp_dir), Path(output_dir), ref)
                            mod_result["derivation_contexts"] = {"sep3_sofa1": retained}
                            output_manifest["derivation_contexts"] = {"sep3_sofa1": retained}
                    with open(
                        os.path.join(output_dir, f"{mod_name}.manifest.json"), "w"
                    ) as f:
                        json.dump(output_manifest, f)
            result["modules"][mod_name] = mod_result
            units_done += 1
            if verbose:
                print(
                    f"   {'✅' if not mod_result['errors'] else '⚠️'} "
                    f"[{units_done}/{n_units_total}] {mod_name}: "
                    f"{len(mod_result['concepts'])} concepts, "
                    f"{_count_rows(mod_result):,} rows, {sp_elapsed:.1f}s"
                )

    # ---- 逐组在子进程中加载 ----
    from collections import deque

    pending_groups = deque(groups)
    while pending_groups:
        group = pending_groups.popleft()
        group_batch_size = int(group.get("_batch_size", batch_size))
        group_stream_output_batches = bool(
            group.get("_stream_output_batches", stream_output_batches)
        )
        group_adaptive_stream_batches = bool(
            group.get("_adaptive_stream_batches", _adaptive_stream_batches)
        )
        stream_retry_attempt = int(group.get("_stream_retry_attempt", 0))
        group_mods = [m for m in group["modules"] if EXTRACT_MODULES.get(m) or m in NATIVE_EVENT_MODULES]
        group_special = list(group["special"])
        if not group_mods and not group_special:
            continue

        for dependency in _special_dependency_modules(group_special):
            if dependency in dependency_failures:
                _refuse_extraction(SpecialDependencyError(
                    dependency_failures[dependency], dependency, dependency_module=dependency,
                ))

        module_specs = [(m, minute_projection.get(m, EXTRACT_MODULES[m])) for m in group_mods]
        group_use_sofa2 = any(_concepts_need_sofa2(c) for _, c in module_specs) or any(
            "sofa2" in m for m in group_special
        )

        spill_parent = os.environ.get("EASYICU_DUCKDB_TEMP_DIR") if rss_guard_threshold_mb is not None else None
        if spill_parent:
            spill_parent = os.path.abspath(os.path.expanduser(spill_parent))
            os.makedirs(spill_parent, exist_ok=True)
        tmp_root = tempfile.mkdtemp(prefix="easyicu_grp_", dir=spill_parent)
        # Committed batches of a memory-failed attempt continue here.
        for resumed_module, held in dict(group.get("_resume_dirs") or {}).items():
            shutil.move(held, os.path.join(tmp_root, resumed_module))
            shutil.rmtree(os.path.dirname(held), ignore_errors=True)
        if verbose:
            rss = get_rss_mb()
            label = " + ".join(group_mods + group_special)
            print(f"\n⏳ {label} ... RSS={rss:.0f}MB")

        # Private special dependencies always use streamed batches.
        requires_batch_process_isolation = (
            group_stream_output_batches
            and any(
                _requires_isolated_stream_batch(database, module)
                for module in group_mods
            )
        ) or any(
            _requires_isolated_stream_batch(database, module)
            for module in _special_dependency_modules(group_special)
        )
        module = (group_mods + group_special)[0]
        batch_workers = group.get("_batch_workers", 1)
        worker_options = {"stop_bound": True} if stop_bound else {}
        if batch_workers > 1:
            # Keep DuckDB, Arrow and native pools inside the batch's CPU slice
            # and give each isolated process only its share of the memory plan.
            cores = server_plans[module]["usable_cores"]
            if max_workers is not None:
                cores = min(cores, max(1, int(max_workers)))
            threads = max(1, min(4, cores // batch_workers))
            worker_options["batch_workers"] = batch_workers
            worker_options["batch_worker_limits"] = {
                **_resource_budget_execution_limits(
                    planning_available_mb / batch_workers, max_workers=threads, stop_bound=True,
                ),
                "arrow_threads": _execution_env_cap("EASYICU_ARROW_THREADS", threads),
                "duckdb_threads": _execution_env_cap("EASYICU_DUCKDB_THREADS", threads),
            }
        proc = mp_ctx.Process(
            target=_extract_module_group_worker,
            args=(
                module_specs,
                group_special,
                database,
                data_path,
                patient_ids_filter,
                group_batch_size,
                tmp_root,
                group_use_sofa2,
                group_stream_output_batches,
                output_dir,
                group_adaptive_stream_batches,
                resource_budget_mb,
                max_workers,
                _frozen_resolver_pool_config(),
                run_stay_binding,  # the run binding stays last
            ),
            # A memory-heavy streamed module may create one fresh process per
            # patient batch so the OS, not allocator heuristics, owns teardown.
            daemon=not requires_batch_process_isolation,
            **({"kwargs": worker_options} if worker_options else {}),
        )
        oom_kills_before = _cgroup_oom_kills()
        # Budgeted groups own one module and already sample the caller tree.
        group_threshold = _guard_threshold(module)
        group_rss_sampler = None if group_threshold is not None else _RSSPeakSampler(interval_seconds=0.5).start()
        cpu_start = _process_tree_cpu_seconds() if module in server_cpu_usage else None
        wall_start = time.monotonic()
        try:
            group_limits = (
                stop_bound_limits
                if _stop_bound_execution(database, group_mods + group_special, num_patients, resource_budget_mb)
                else resource_execution_limits
            )
            _start_extraction_worker(proc, group_limits, **({"coordinator": True} if batch_workers > 1 else {}))
            tripped, observation = _join_extraction_worker(proc, group_threshold)
        finally:
            if group_rss_sampler is not None:
                group_rss = group_rss_sampler.stop()
        if cpu_start is not None:
            server_cpu_usage[module].append(
                (_process_tree_cpu_seconds() - cpu_start, time.monotonic() - wall_start)
            )
        if group_threshold is not None:
            rss_observations[module].append(observation)
            group_rss = {"peak_rss_mb": observation.get("process_tree_peak_rss_mb", 0.0)}
        if tripped:
            planned = _partition_count(num_patients, group_batch_size)
            history = rss_downgrades[module]
            shutil.rmtree(tmp_root)
            if module_resource_plans[module].reason_code == "explicit_batch_size" and module not in stop_bound_modules:
                reason = "resource_budget_rss_explicit_batch"
            elif not oom_stream_fallback_allowed:
                reason = "resource_budget_rss_streaming_unavailable"
            elif group_batch_size <= _RSS_GUARD_BATCH_FLOOR:
                reason = "resource_budget_rss_floor_exhausted"
            else:
                reason = None
            peak = observation["process_tree_peak_rss_mb"]
            if reason:
                receipt = _rss_guard_receipt(module, group_batch_size, 0, planned)
                receipt.pop("cgroup_memory_unavailable_reason", None)
                receipt.update(observation, guard_code=reason)
                _refuse_extraction(ExtractionResourceBudgetExceeded(
                    module, reason, group_batch_size, receipt,
                ))
            next_size = _rss_retry_batch_size(
                group_batch_size, group_threshold, peak, first_retry=not history,
            )
            event = {
                **_rss_downgrade_event(group_batch_size, next_size, group_threshold, observation),
                "modules": [module],
                "level": "module_worker",
                "previous_planned_batch_count": planned,
                "retry_planned_batch_count": _partition_count(num_patients, next_size),
                "from_one_shot": not group_stream_output_batches,
            }
            history.append(event)
            result["stream_retry_history"].append(event)
            result["stream_output_batches"] = True
            pending_groups.appendleft({
                "modules": group_mods,
                "special": group_special,
                "_batch_size": next_size,
                "_stream_output_batches": True,
                "_adaptive_stream_batches": False,
            })
            continue
        oom_kill_delta = _oom_kill_delta(oom_kills_before, _cgroup_oom_kills())

        # 组 worker 硬崩溃（如 OOM kill）：已完成模块正常读回；未完成的
        # 模块拆成单模块组重试一次，避免一个组的失败拖垮整组输出。
        crashed = proc.exitcode not in (0, None)
        incomplete_mods = [
            m
            for m in group_mods
            if not os.path.exists(os.path.join(tmp_root, m, "_manifest.json"))
        ]
        special_incomplete = bool(group_special) and not os.path.exists(
            os.path.join(tmp_root, _SPECIAL_OUTPUT_DIRNAME, "_manifest.json")
        )
        can_split = len(group_mods) + (1 if group_special else 0) > 1
        incomplete = bool(incomplete_mods or special_incomplete)
        worker_failure_path = os.path.join(
            tmp_root, _EXTRACTION_WORKER_FAILURE_DIRNAME
        )
        attempt_failures: list = []
        if os.path.isdir(worker_failure_path) or incomplete:
            persisted_worker_failures = _persist_worker_failures(
                output_dir=output_dir,
                temp_root=tmp_root,
                database=database,
                group_modules=group_mods,
                group_special=group_special,
                failed_modules=incomplete_mods,
                special_incomplete=special_incomplete,
                worker_exit_code=proc.exitcode,
                batch_size=group_batch_size,
                stream_output_batches=group_stream_output_batches,
                retry_attempt=stream_retry_attempt,
            )
            result["worker_failures"].extend(persisted_worker_failures)
            attempt_failures = list(persisted_worker_failures)
            for failure in attempt_failures:
                if failure.get("exception_type") == "SpecialDependencyError" and failure.get("reason_code"):
                    shutil.rmtree(tmp_root, ignore_errors=True)
                    dependency = failure.get("dependency_module")
                    _refuse_extraction(SpecialDependencyError(
                        failure["reason_code"],
                        dependency or "Sepsis-3 dependencies could not be staged",
                        dependency_module=dependency,
                    ))
        # A one-shot the planner chose from a stale or optimistic profile may
        # be streamed instead whenever the caller allowed streamed output.
        group_may_stream = group_stream_output_batches or oom_stream_fallback_allowed
        if explicit_budget and any(
            module_resource_plans[module].reason_code == "explicit_batch_size"
            for module in group_mods + group_special
        ):
            group_may_stream = False
        memory_error_modules = (
            [] if crashed else _module_memory_errors(tmp_root, group_mods)
        )
        memory_evidence = (
            _worker_memory_evidence(proc.exitcode, attempt_failures, oom_kill_delta)
            if crashed and incomplete
            else None
        )
        if crashed and incomplete:
            failure_class = _worker_failure_class(
                proc.exitcode, attempt_failures, oom_kill_delta
            )
            for summary in attempt_failures:
                summary["failure_class"] = failure_class
                summary["memory_evidence"] = memory_evidence
                summary["oom_kill_delta"] = oom_kill_delta
        crash_retry = _crash_retry_batch_size(
            crashed=bool(memory_evidence) or bool(memory_error_modules),
            stream_output_batches=group_may_stream,
            adaptive=group_adaptive_stream_batches,
            attempt=stream_retry_attempt,
            batch_size=group_batch_size,
        )
        unverified_kill = None
        unverified_kill_retried = bool(group.get("_unverified_kill_retried"))
        unverified_kill_candidate = (
            crash_retry is None
            and crashed
            and incomplete
            and not can_split
            and group_may_stream
            and group_batch_size > 1
            and not unverified_kill_retried
            and _unverified_kill_retry_eligible(
                proc.exitcode, attempt_failures, oom_kill_delta
            )
        )
        ledger_state = (
            _unverified_kill_ledger_state(tmp_root, group_mods)
            if unverified_kill_candidate else None
        )
        if ledger_state == "stream_ledger_unreadable":
            # The retry budget cannot be proven unspent: refuse, and say why.
            for summary in attempt_failures:
                summary["unverified_kill_retry_refused"] = ledger_state
        if unverified_kill_candidate and ledger_state is None:
            # No OOM counter on this host (macOS/Windows): one retry at half
            # the batch, resuming from the committed batches (#13 C).
            unverified_kill = {
                "kind": "unverified_kill_retry",
                "level": "module_worker",
                "previous_batch_size": group_batch_size,
                "batch_size": _next_oom_retry_batch_size(group_batch_size),
                "worker_exit_code": proc.exitcode,
                "oom_kill_counter": "unavailable",
                # Supporting evidence only: the sampled peak of this process
                # tree while the worker ran, and the host's memory.
                "process_tree_peak_rss_mb": group_rss["peak_rss_mb"],
                "host_total_memory_mb": _host_total_memory_mb(),
            }
            crash_retry = (unverified_kill["batch_size"], "unverified_kill_retry")
            for summary in attempt_failures:
                summary["unverified_kill_retry"] = True
        can_retry_smaller = crash_retry is not None
        if can_retry_smaller and not can_split:
            retry_batch_size, retry_policy = crash_retry
            retry_modules = list(group_mods)
            retry_special = list(group_special)
            result["stream_retry_history"].append(
                {
                    "modules": retry_modules + retry_special,
                    "level": "module_worker",
                    "worker_exit_code": proc.exitcode,
                    "attempt": stream_retry_attempt + 1,
                    "previous_batch_size": group_batch_size,
                    "retry_batch_size": retry_batch_size,
                    "policy": retry_policy,
                    **(
                        {
                            "process_tree_peak_rss_mb": unverified_kill[
                                "process_tree_peak_rss_mb"
                            ],
                            "host_total_memory_mb": unverified_kill["host_total_memory_mb"],
                        }
                        if unverified_kill else {}
                    ),
                    "from_one_shot": not group_stream_output_batches,
                    "memory_error_in_module": bool(memory_error_modules),
                    "memory_evidence": memory_evidence or (
                        "memory_exception" if memory_error_modules else None
                    ),
                    "oom_kill_delta": oom_kill_delta,
                }
            )
            logger.warning(
                "stream_batch_oom_retry: %s worker exit=%s; batch_size %s -> %s "
                "(attempt %s, %s)",
                retry_modules + retry_special, proc.exitcode, group_batch_size,
                retry_batch_size, stream_retry_attempt + 1, retry_policy,
            )
            if verbose:
                print(
                    f"   ⚠️ worker exit={proc.exitcode}; adaptive memory retry "
                    f"{retry_modules + retry_special}: "
                    f"batch_size {group_batch_size} -> {retry_batch_size} "
                    f"(attempt {stream_retry_attempt + 1}, {retry_policy})"
                )
            held_dirs = _hold_resumable_module_dirs(tmp_root, retry_modules)
            if unverified_kill:
                _record_unverified_kill_in_ledgers(held_dirs, unverified_kill)
            pending_groups.appendleft(
                {
                    "modules": retry_modules,
                    "special": retry_special,
                    "_batch_size": retry_batch_size,
                    "_stream_output_batches": True,
                    "_adaptive_stream_batches": group_adaptive_stream_batches,
                    "_stream_retry_attempt": stream_retry_attempt + 1,
                    # The retry continues after the last committed batch.
                    "_resume_dirs": held_dirs,
                    "_unverified_kill_retried": (
                        unverified_kill_retried or unverified_kill is not None
                    ),
                }
            )
            # Do not publish an error result from the killed attempt.  Its
            # private temporary directory is removed below; earlier completed
            # modules in the database output remain untouched.
            group_mods = []
            group_special = []
        elif memory_error_modules and can_split:
            # A module that ran out of memory inside a shared group worker is
            # retried alone at the same batch; alone, it halves from there.
            for m in reversed(memory_error_modules):
                pending_groups.appendleft(
                    {
                        "modules": [m],
                        "special": [],
                        "_batch_size": group_batch_size,
                        "_stream_output_batches": group_stream_output_batches,
                        "_adaptive_stream_batches": group_adaptive_stream_batches,
                        "_stream_retry_attempt": stream_retry_attempt,
                        "_unverified_kill_retried": unverified_kill_retried,
                        "_resume_dirs": _hold_resumable_module_dirs(tmp_root, [m]),
                    }
                )
            group_mods = [m for m in group_mods if m not in memory_error_modules]
        elif crashed and can_split and incomplete:
            if verbose:
                retry_units = incomplete_mods + (
                    group_special if special_incomplete else []
                )
                print(
                    f"   ⚠️ group worker exit={proc.exitcode}; "
                    f"retrying individually: {retry_units}"
                )
            if special_incomplete:
                pending_groups.appendleft(
                    {
                        "modules": [],
                        "special": group_special,
                        "_batch_size": group_batch_size,
                        "_stream_output_batches": group_stream_output_batches,
                        "_adaptive_stream_batches": group_adaptive_stream_batches,
                        "_stream_retry_attempt": stream_retry_attempt,
                        "_unverified_kill_retried": unverified_kill_retried,
                    }
                )
                group_special = []
            for m in reversed(incomplete_mods):
                pending_groups.appendleft(
                    {
                        "modules": [m],
                        "special": [],
                        "_batch_size": group_batch_size,
                        "_stream_output_batches": group_stream_output_batches,
                        "_adaptive_stream_batches": group_adaptive_stream_batches,
                        "_stream_retry_attempt": stream_retry_attempt,
                        "_unverified_kill_retried": unverified_kill_retried,
                        # Only a memory failure keeps committed batches; an
                        # unknown kill starts the module again.
                        "_resume_dirs": (
                            _hold_resumable_module_dirs(tmp_root, [m])
                            if memory_evidence else {}
                        ),
                    }
                )
            group_mods = [m for m in group_mods if m not in incomplete_mods]

        for mod_name in group_mods:
            try:
                mod_result = _collect_module_result(
                    os.path.join(tmp_root, mod_name), mod_name, group_batch_size,
                    group_stream_output_batches,
                )
            except FirstInHospProducerError as exc:
                shutil.rmtree(tmp_root, ignore_errors=True)
                if native_export_v2:
                    exc.quarantine = _quarantine_unpublished_outputs(output_dir, entries_before_extraction, exc)
                raise
            result["modules"][mod_name] = mod_result
            units_done += 1
            if verbose:
                status = "✅" if not mod_result["errors"] else "⚠️"
                print(
                    f"   {status} [{units_done}/{n_units_total}] {mod_name}: "
                    f"{len(mod_result['concepts'])} concepts, "
                    f"{_count_rows(mod_result):,} rows, {mod_result['elapsed']:.1f}s"
                    + (
                        f" | errors: {mod_result['errors']}"
                        if mod_result["errors"]
                        else ""
                    )
                    + (
                        f" | warnings: {mod_result['warnings']}"
                        if mod_result.get("warnings")
                        else ""
                    )
                )

        if group_special:
            _collect_special_results(
                os.path.join(tmp_root, _SPECIAL_OUTPUT_DIRNAME), group_special, group_batch_size,
            )

        # 清理临时目录
        shutil.rmtree(tmp_root, ignore_errors=True)

    result["module_execution_limits"] = {
        module: _module_execution_limits(module) for module in sorted(result["modules"])
    }
    result["overridden_modules"] = [
        module for module, limits in result["module_execution_limits"].items()
        if limits != resource_execution_limits
    ]

    result["storage_fallbacks"] = list(read_scan_fallback_log(scan_fallback_log))
    # Per table actually read: the layout the storage policy used, with the
    # fallback reason when a bucket cache was bypassed (formal-run receipt F2).
    result["storage_reads"] = table_layout_receipt(
        read_table_read_log(scan_fallback_log), result["storage_fallbacks"]
    )
    # Every file any worker consumed, from the storage owner's table_consumed
    # events in the shared run log (formal-run receipt, delta9p B9P-CSV-BINDING).
    from ..storage_layout import read_consumed_log

    result["storage_consumed"] = [dict(e) for e in read_consumed_log(scan_fallback_log)]
    # The run binding's digest as the parent holds it: the snapshot every
    # group worker and isolated child verifies against (each extends it in its
    # own process; those extensions are not merged back here).
    from ..storage_binding import binding_summary, binding_unit

    with binding_unit(run_stay_binding):
        run_binding = binding_summary()
    result["storage_binding"] = {
        "digest": run_binding.digest,
        "files": run_binding.files,
        "scope": "parent_run_binding",
    }
    # What served every consumed table, from every worker's table_layout
    # events; a consumed table without one is storage_layout_unrecorded (D10D).
    from ..storage_layout import consumed_table_layouts, read_layout_log

    result["storage_binding"]["tables"] = consumed_table_layouts(
        result["storage_consumed"], read_layout_log(scan_fallback_log)
    )
    # Declared tables with no physical source that were read as empty, from
    # every worker (delta17w); each module's own are in its receipt.
    from ..storage_layout import read_unavailable_log

    result["storage_unavailable"] = [dict(e) for e in read_unavailable_log(scan_fallback_log)]
    if previous_fallback_log is None:
        os.environ.pop(SCAN_FALLBACK_LOG_ENV, None)
    else:
        os.environ[SCAN_FALLBACK_LOG_ENV] = previous_fallback_log
    os.unlink(scan_fallback_log)

    if native_export_v2:
        assert output_dir is not None
        try:
            result["native_export_v2"] = _publish_native_export_v2(
                database=database,
                data_path=data_path,
                output_dir=output_dir,
                modules=modules,
                max_patients=max_patients,
                result=result,
                **({"concept_projection": minute_projection} if minute_projection else {}),
                require_stay_time_bounds=True,
                expected_patient_ids=next(iter(patient_ids_filter.values())),
            )
        except Exception as exc:
            quarantine = _quarantine_unpublished_outputs(
                output_dir, entries_before_extraction, exc
            )
            from ..concept.value_kind import ConceptValueKindUndeclared

            if isinstance(exc, (ConceptValueKindUndeclared, FirstInHospProducerError)):
                # The typed refusal itself, unpublished (no root manifest).
                exc.quarantine = quarantine
                raise
            error = (
                exc if isinstance(exc, NativeExportTimeBoundsDependencyError)
                else NativeExportPublicationError(
                    f"{exc} [unpublished files moved to {quarantine}]",
                    quarantine=quarantine,
                )
            )
            error.quarantine = quarantine
            # The run's storage evidence survives the refusal (D10D).
            error.storage_evidence = {
                "storage_consumed": list(result.get("storage_consumed", [])),
                "storage_fallbacks": list(result.get("storage_fallbacks", [])),
            }
            if error is exc:
                raise
            raise error from exc
        finish_native_export(output_dir)

    total_elapsed = time.time() - t_start
    result["total_elapsed"] = round(total_elapsed, 1)
    if server_plans and run_cpu_start is not None:
        result["observed_concurrency"] = round(
            (_process_tree_cpu_seconds() - run_cpu_start) / (time.monotonic() - run_wall_start), 1,
        )

    if verbose:
        rss = get_rss_mb()
        total_concepts = sum(len(m["concepts"]) for m in result["modules"].values())
        total_rows = sum(_count_rows(m) for m in result["modules"].values())
        all_errors = [e for m in result["modules"].values() for e in m["errors"]]
        all_warnings = [
            w for m in result["modules"].values() for w in m.get("warnings", [])
        ]
        print(f"\n{'=' * 60}")
        print(
            f"✅ {database} 完成: {total_concepts} concepts, "
            f"{total_rows:,} rows, {total_elapsed:.1f}s"
        )
        print(
            f"   RSS: {rss:.0f}MB" + (f"  |  输出: {output_dir}" if output_dir else "")
        )
        if all_errors:
            logger.warning(f"{len(all_errors)} 错误: {all_errors[:5]}")
        if all_warnings:
            logger.warning(f"{len(all_warnings)} 警告: {all_warnings[:5]}")
        print(f"{'=' * 60}")

    return _public_extraction_result(result)


def _public_extraction_result(result: dict) -> dict:
    """The Python API's return: each module's ``source_bounds`` without the private per-stay ledger.

    The ledger (stay keys) serves the publication gate inside this call; the
    caller gets the counts only (N31 review, F).
    """
    for module_result in (result.get("modules") or {}).values():
        if isinstance(module_result, dict) and isinstance(module_result.get("source_bounds"), Mapping):
            module_result["source_bounds"] = strip_private_ledgers(module_result["source_bounds"])
    return result


def extract_all_databases(
    databases: Optional[List[str]] = None,
    data_paths: Optional[Dict[str, str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    modules: Optional[List[str]] = None,
    max_patients: Optional[int] = None,
    batch_size: Optional[int] = None,
    native_export_v2: Optional[bool] = None,
    verbose: bool = True,
) -> Dict:
    """逐库逐模块子进程隔离提取所有数据库的全部特征。

    每个模块运行在独立子进程中，主进程内存几乎不增长。
    适用于 16GB 内存环境。

    Args:
        databases: 要提取的数据库列表（None = 全部 6 个: sic, aumc, hirid, mimic, miiv, eicu）
        data_paths: {database: path} 覆盖默认路径
        output_dir: 输出根目录（每个库一个子目录）
        modules: 要提取的模块列表（None = 全部）
        max_patients: 每个库的患者数量限制
        batch_size: 子进程内患者分批大小
        native_export_v2: 输出到磁盘时默认为每个完整数据库发布 native-v2
            统一 schema 与 typed metadata package；False 显式关闭
        verbose: 是否打印进度

    Returns:
        dict: {database_name: extract_database() 返回值}

    Examples:
        >>> results = extract_all_databases(output_dir='/tmp/all_export')
        >>> for db, r in results.items():
        ...     print(f"{db}: {r['num_patients']:,} patients, {r['total_elapsed']:.0f}s")
    """
    import time

    if databases is None:
        databases = ["sic", "aumc", "hirid", "mimic", "miiv", "eicu"]

    merged_paths = _build_default_db_paths()
    if data_paths:
        merged_paths.update(data_paths)

    # One multi-source run must pass every root before its first source reads.
    from ..resources import load_data_sources
    from ..storage_seal_publication import (
        assert_roots_published,
        configured_publication_roots,
    )

    configs = load_data_sources()
    roots = []
    for db in databases:
        path = merged_paths.get(db)
        if path is not None:
            config = configs.get(db)
            roots.extend(
                configured_publication_roots(config, path)
                if config is not None
                else [path]
            )
    assert_roots_published(roots, excluded_paths=_extraction_output_paths(output_dir))

    t_start = time.time()
    results = {}

    if verbose:
        print(f"\n{'#' * 60}")
        print(f"# extract_all_databases: {len(databases)} 个数据库")
        print(f"# 模块: {modules or '全部'}")
        print(f"# 输出: {output_dir or '仅内存'}")
        print(f"{'#' * 60}")

    for db_idx, db in enumerate(databases):
        dp = merged_paths.get(db)
        if dp is None:
            if verbose:
                print(f"\n⚠️ 跳过 {db}: 无数据路径")
            continue

        if not os.path.isdir(dp):
            if verbose:
                print(f"\n⚠️ 跳过 {db}: 路径不存在 {dp}")
            continue

        db_output = None
        if output_dir is not None:
            db_output = os.path.join(str(output_dir), db)

        if verbose:
            print(f"\n{'━' * 60}")
            print(f"  [{db_idx + 1}/{len(databases)}] 🏥 {db.upper()}")
            print(f"{'━' * 60}")

        try:
            r = extract_database(
                database=db,
                data_path=dp,
                output_dir=db_output,
                modules=modules,
                max_patients=max_patients,
                batch_size=batch_size,
                native_export_v2=native_export_v2,
                verbose=verbose,
            )
            results[db] = r
        except Exception as e:
            if verbose:
                print(f"  ❌ {db} 失败: {e}")
            results[db] = {"error": str(e)}

    total = time.time() - t_start

    if verbose:
        print(f"\n{'#' * 60}")
        print(f"# 全部完成: {total:.1f}s")
        for db, r in results.items():
            if "error" in r:
                print(f"#   {db}: ❌ {r['error']}")
            else:
                nc = sum(len(m["concepts"]) for m in r["modules"].values())
                nr = sum(
                    (
                        int(m.get("rows", 0))
                        if "rows" in m
                        else sum(
                            len(v) if hasattr(v, "__len__") else 0
                            for v in m["concepts"].values()
                        )
                    )
                    for m in r["modules"].values()
                )
                print(
                    f"#   {db}: {r['num_patients']:,} patients, "
                    f"{nc} concepts, {nr:,} rows, {r['total_elapsed']:.0f}s"
                )
        print(f"{'#' * 60}")

    return results
