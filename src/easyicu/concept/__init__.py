"""Concept dictionary utilities inspired by ricu."""

from __future__ import annotations

from easyicu.runtime import duckdb_spill
import contextvars
import copy
import functools
import json
import logging
import os
import re
import time
import operator
from collections import OrderedDict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from dataclasses import dataclass, field, replace, asdict
from pathlib import Path
from threading import Condition, Lock, RLock, local as thread_local
import weakref
from typing import Dict, FrozenSet, Iterable, List, Mapping, MutableMapping, Optional, Union

import numpy as np
import pandas as pd

from ..value_failures import TYPED_VALUE_FAILURES
from ..config import DataSourceConfig
from ..hospital_mortality import DENSE_STATUS_BINDINGS
from ..datasource import (
    DuckDBQueryInterrupted, FilterOp, FilterSpec, ICUDataSource,
    _duckdb_path,
)
from ..storage_layout import StorageIntegrityError
from ..utils.declared_units import UndeclaredUnitError
from ..source_bounds import SourceBoundsAuditError
from ..table import ICUTable, WinTbl
from .lab_family_c import EXACT_GAP as _FAMILY_C_EXACT_GAP
from .lab_family_c import GAP_CALLBACKS as _FAMILY_C_GAP_CALLBACKS
from .lab_family_c import prepare_gap as _prepare_family_c_gap
from .lab_family_c import source_table_loader as _family_c_source_loader
from .mimic_ventilation import validate_chart_vent_definition, ventilation_episodes
from .callbacks import ConceptCallbackContext, execute_concept_callback
from .availability_signal import (
    ConceptAvailabilityRecord,
    TypedAbsenceSink,
    set_table_availability,
    table_availability,
)
from .c565_renal_history import FIELDS as _C565_RENAL_HISTORY_FIELDS
from .c565_renal_history import (
    add_carevue_history_window,
    load_renal_history_field,
    renal_history_absence,
)
from .data_source_contract import ConceptDataSourceStorage
from .fio2_set import load_fio2_set
from .merge_time_index import (
    batch_time_axis,
    declare_resolved_time_index,
    merge_index_name,
    record_empty_index_fill,
    validate_row_bearing_axes,
)
from ..utils import compat

logger = logging.getLogger(__name__)

#: Outcome status concepts recorded after ICU discharge by definition (an
#: in-hospital death); the loader keeps them past the post-discharge allowance.
POST_DISCHARGE_OUTCOME_CONCEPTS = frozenset({"death"})
# Rows of an SQL hourly SUM whose terms were bounded per value in SQL. ricu
# bounds each value, then aggregates; the hourly total is not bounded again.
_SQL_ROW_BOUNDED_COLUMN = "__easyicu_sql_row_bounded"
# Scope of the approved computed-output bound fix (S3017).
_BOUNDED_COMPUTED_OUTPUTS = frozenset(
    {"age", "apache_iv", "apache_iv_pred_hosp_mort", "height", "norepi_equiv", "weight"}
)

# 全局调试开关 - 设置为 False 可以减少输出
DEBUG_MODE = False

# 避免在分批/分块加载时重复打印同一条 availability 提示
_MISSING_SOURCE_WARNED: set[tuple[str, ...]] = set()

# Concepts that require hourly maxima (vasoactive infusion rates)
VASO_RATE_CONCEPTS = {"dopa_rate", "dobu_rate", "epi_rate", "norepi_rate", "adh_rate"}

# These phenotype callbacks consume already interval-aligned inputs and return
# one row per entity/time key. Re-aggregating their multi-column receipts drops
# categorical provenance columns (for example the creatinine baseline source).
_PREAGGREGATED_CALLBACK_OUTPUTS = frozenset(
    {"kdigo_aki", "kdigo_creatinine", "kdigo_uo"}
)

_MIMIC_SOURCE_CLOCK_OPERANDS = {
    "miiv": frozenset({"crea"}),
    "mimic": frozenset({"crea", "po2", "fio2", "mech_vent"}),
}

# 窗口/递归聚合方法的概念级覆盖 —— 单一声明式来源（REFACTOR 2026-06）。
# 这些是 change_interval 在同一时间桶内聚合"最终概念值"时使用的标量方法，
# 区别于概念字典里的 per-source `aggregate` 列表（后者是每个数据源各自的聚合）。
# 历史上这两条规则以散落的 `if concept_name == 'gcs'` / `sofa_max_concepts`
# 内联在 _apply_change_interval 流程里，难审计；现集中到此表。
# 值为 (method, force):
#   - force=True : 始终覆盖为 method（即使传入了别的显式聚合）—— 用于 gcs，
#                  取窗口最小值（最差神经状态），与 R ricu recursive gcs 一致。
#   - force=False: 仅当未另行确定聚合方法 (agg_method is None) 时套用 —— 用于
#                  sofa_cardio / sofa2_cardio，取窗口最大值保留升压药尖峰严重度，
#                  默认 median 会把尖峰稀释，ricu 取窗口最大。
WINDOW_AGGREGATE_OVERRIDES: Dict[str, tuple] = {
    "gcs": ("min", True),
    "sofa_cardio": ("max", False),
    "sofa2_cardio": ("max", False),
}


from .source_duration import (  # noqa: E402
    declare_dur_var_hours as _declare_dur_var_hours,
    drop_negative_source_end_durations as _drop_negative_source_end_durations,
    normalize_source_dur_var_hours as _normalize_source_dur_var_hours,
    source_duration_is_end as _source_duration_is_end,
)


def resolve_window_aggregate(concept_name: str, agg_method):
    """套用概念级窗口聚合覆盖，返回最终的 agg_method（纯函数，便于单测）。

    语义与历史内联实现逐字等价：force=True 始终覆盖（除非已等于目标方法），
    force=False 仅在 agg_method 为 None 时套用。未登记的概念原样返回。
    """
    override = WINDOW_AGGREGATE_OVERRIDES.get(concept_name)
    if override is None:
        return agg_method
    method, force = override
    if force:
        if agg_method is None or (isinstance(agg_method, str) and agg_method != method):
            return method
        return agg_method
    if agg_method is None:
        return method
    return agg_method


class _AvailabilityLoadContext:
    """Per-call mutable state for optional concept availability tracking."""

    def __init__(self, database: str) -> None:
        self.database = database
        self.sources_defined: Dict[str, tuple[str, ...]] = {}
        self.missing_tables: Dict[str, set[str]] = {}
        self._lock = RLock()

    def set_sources(self, concept_name: str, sources: Iterable[ConceptSource]) -> None:
        source_names = tuple(
            dict.fromkeys(
                str(source.table) if source.table else f"callback:{source.callback.strip()}"
                for source in sources
                if source.table or (source.callback and source.callback.strip())
            )
        )
        with self._lock:
            self.sources_defined[concept_name] = source_names

    def record_source_unavailable(self, concept_name: str, table_name: object) -> None:
        if not table_name:
            return
        with self._lock:
            self.missing_tables.setdefault(concept_name, set()).add(str(table_name))

    def missing_for(self, concept_name: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self.missing_tables.get(concept_name, set())))

    def sources_for(self, concept_name: str) -> tuple[str, ...]:
        with self._lock:
            return self.sources_defined.get(concept_name, ())

def _debug(msg: str) -> None:
    if DEBUG_MODE:
        logger.debug(msg)

def _safe_serialize(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple, set)):
        return [_safe_serialize(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _safe_serialize(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            return str(value)
    return str(value)

def _default_id_columns_for_db(db_name: Optional[str]) -> List[str]:
    """Return canonical identifier columns for a given database."""

    db = (db_name or "").lower()
    mapping = {
        "eicu": ["patientunitstayid"],
        "eicu_demo": ["patientunitstayid"],
        "aumc": ["admissionid"],
        "hirid": ["patientid"],
        "sic": ["CaseID"],  # 🔧 FIX 2025-01-31: Use CaseID (uppercase) to match actual SICdb data
        "miiv": ["stay_id"],
        # 🔧 FIX 2026-06: mimic_demo 是 MIMIC-III demo (physionet mimiciii-demo/1.4),
        # 与 mimic 一样用 icustay_id, 而非 miiv 的 stay_id。此前误置为 stay_id 会导致
        # 空/默认结果的 id 列与真实数据(icustay_id)不一致, SOFA 合并报 ID 冲突。
        "mimic_demo": ["icustay_id"],
        "mimic": ["icustay_id"],  # 🔧 FIX 2026-02-06: MIMIC-III uses icustay_id
    }

    # Check explicit mapping first (mimic → icustay_id, miiv → stay_id)
    if db in mapping:
        return mapping[db]
    # Fallback for mimic variants (MIMIC-III family uses icustay_id; miiv 不以 'mimic' 开头)
    if db.startswith("mimic"):
        return ["icustay_id"]
    return mapping.get(db, ["stay_id"])


def _mimic_episode_upper_for_rows(
    bounds: pd.DataFrame,
    *,
    post_discharge_hours: float,
    fallback_hours: float,
) -> pd.Series:
    """Return each row's last plausible ICU-relative event hour.

    ``bounds`` carries ``los`` days and/or ``intime``/``outtime`` datetimes
    per row. Preference mirrors the native-v2 publisher
    (``outcome.los_icu`` first, episode length second, 366-day sanity
    fallback last) so producer staging and publication agree on the window.
    """

    upper = pd.Series(np.nan, index=bounds.index, dtype="float64")
    if "los" in bounds.columns:
        los_days = pd.to_numeric(bounds["los"], errors="coerce")
        valid_los = los_days.notna() & (los_days >= 0)
        upper = upper.where(
            ~valid_los, los_days * 24.0 + float(post_discharge_hours)
        )
    if "intime" in bounds.columns and "outtime" in bounds.columns:
        episode = (
            pd.to_datetime(bounds["outtime"], errors="coerce", utc=True)
            - pd.to_datetime(bounds["intime"], errors="coerce", utc=True)
        ).dt.total_seconds() / 3600.0
        valid_episode = episode.notna() & (episode >= 0)
        missing = upper.isna() & valid_episode
        upper = upper.where(~missing, episode + float(post_discharge_hours))
    return upper.fillna(float(fallback_hours))


def _mimic_episode_upper_by_stay(
    bounds: pd.DataFrame,
    *,
    stay_column: str,
    post_discharge_hours: float,
    fallback_hours: float,
) -> pd.Series:
    """Return each MIMIC stay's last plausible ICU-relative event hour."""

    stays = pd.to_numeric(bounds[stay_column], errors="coerce")
    valid = stays.notna()
    upper = _mimic_episode_upper_for_rows(
        bounds.loc[valid],
        post_discharge_hours=post_discharge_hours,
        fallback_hours=fallback_hours,
    )
    keyed = pd.DataFrame(
        {"stay": stays.loc[valid].astype(np.int64), "upper": upper}
    )
    return keyed.groupby("stay", sort=False)["upper"].max()


def _eicu_episode_upper_by_stay(
    bounds: pd.DataFrame,
    *,
    stay_column: str,
    post_discharge_hours: float,
    fallback_hours: float,
) -> pd.Series:
    """Return each eICU stay's last plausible ICU-relative event hour.

    ``bounds`` carries ``unitdischargeoffset`` minutes from the ``patient``
    table (0 is unit admission). Preference mirrors the native-v2 publisher
    (``outcome.los_icu`` first, 366-day sanity fallback last) so producer
    staging and publication agree on the window.
    """

    stays = pd.to_numeric(bounds[stay_column], errors="coerce")
    discharge_min = pd.to_numeric(
        bounds["unitdischargeoffset"], errors="coerce"
    )
    valid_stay = stays.notna()
    upper = pd.Series(np.nan, index=bounds.index, dtype="float64")
    valid_discharge = (
        valid_stay & discharge_min.notna() & (discharge_min >= 0)
    )
    upper = upper.where(
        ~valid_discharge,
        discharge_min / 60.0 + float(post_discharge_hours),
    )
    upper = upper.fillna(float(fallback_hours))
    keyed = pd.DataFrame(
        {"stay": stays.loc[valid_stay].astype(np.int64),
         "upper": upper.loc[valid_stay]}
    )
    return keyed.groupby("stay", sort=False)["upper"].max()


# AUMC clock units per hour as loaded: ICUDataSource converts every declared
# AUMC time column from source milliseconds to minutes by database name
# (datasource.py). The unit is declared there, never inferred here; the former
# median rule (> 1e9 → milliseconds) read the batch's values (lead-r13
# magnitude-inference sweep, #5).
_AUMC_LOADED_UNITS_PER_HOUR = 60.0


def _aumc_episode_upper_hours(
    admittedat: pd.Series,
    dischargedat: pd.Series,
    *,
    scale: float,
    post_discharge_hours: float,
    fallback_hours: float,
) -> pd.Series:
    """Return each AUMC admission's last plausible ICU-relative event hour."""

    discharge_hours = (
        pd.to_numeric(dischargedat, errors="coerce")
        - pd.to_numeric(admittedat, errors="coerce")
    ) / scale
    return discharge_hours.add(float(post_discharge_hours)).fillna(
        float(fallback_hours)
    )


# SICdb raw time columns, in seconds from the PDMS admission (official schema).
# Every other SIC time column reaching the concept layer is ICU-relative hours.
_SIC_RAW_SECOND_COLUMNS = frozenset({"ICUOffset", "Offset", "OffsetEnd", "OffsetDrugEnd"})


def _sic_episode_upper_by_stay(
    bounds: pd.DataFrame,
    *,
    stay_column: str,
    post_discharge_hours: float,
    fallback_hours: float,
) -> pd.Series:
    """Return each SICdb case's last plausible ICU-relative event hour.

    ``bounds`` carries ``cases.ICUOffset`` and ``cases.TimeOfStay`` seconds on
    the PDMS clock; conflicting rows for one case are refused.
    """

    if bounds.duplicated(subset=[stay_column], keep=False).any():
        conflicting = bounds.drop_duplicates().duplicated(
            subset=[stay_column], keep=False
        )
        if conflicting.any():
            raise ValueError(
                "SICdb cases contains conflicting ICU episode bounds"
            )
    bounds = bounds.drop_duplicates(subset=[stay_column], keep="last")
    upper = (
        pd.to_numeric(bounds["TimeOfStay"], errors="coerce")
        - pd.to_numeric(bounds["ICUOffset"], errors="coerce")
    ) / 3600.0 + float(post_discharge_hours)
    return pd.Series(
        upper.fillna(float(fallback_hours)).to_numpy(),
        index=bounds[stay_column].to_numpy(),
    )


_WINDOW_DURATION_COLUMNS = frozenset(
    {"dur_var", "duration", "dur", "endtime", "end_time", "stop", "end"}
)


def _floor_point_windows_to_interval(
    frame: pd.DataFrame, index_column: Optional[str], interval
) -> pd.DataFrame:
    """Put a window table's duration-less rows on the interval grid.

    Audit round 2 (R2-04): eICU ``mech_vent`` is point evidence (an airway
    start, a device row) with no auditable stop, so it has no duration and
    skipped both window expansion and ``change_interval``.  Its rows, and the
    ``vent_ind`` built from them, stayed at minute offsets (3.25 h) and never
    met the hourly rows of every other concept: ventilator-parameter hours had
    no ``vent_ind`` and SOFA respiration scored 2 instead of 3-4.  Each point
    is evidence for its own hour only; nothing is extended.
    """

    if (
        frame.empty
        or not index_column
        or index_column not in frame.columns
        or not pd.api.types.is_numeric_dtype(frame[index_column])
    ):
        return frame
    step = pd.to_timedelta(interval).total_seconds() / 3600.0
    if step <= 0:
        return frame
    out = frame.copy()
    out[index_column] = np.floor(out[index_column] / step) * step
    return out.drop_duplicates().reset_index(drop=True)


def _quarantine_rows_outside_icu_episode(
    frame: pd.DataFrame,
    *,
    event_hours: pd.Series,
    upper_hours: pd.Series,
    allowed_pre_hours: float,
    db_label: str,
    keep_post_discharge: bool = False,
) -> pd.DataFrame:
    """Drop rows outside ``[-allowed_pre_hours, per-row upper]``.

    ``keep_post_discharge`` drops only the pre-admission side: an outcome
    status recorded at hospital discharge (eICU in-hospital death) lies past
    the ICU episode by definition.

    2026-09-18 v6: MIMIC-III/IV hospital tables are stay-mapped by rolling
    join, so one ICU stay can attract years of cross-admission events (miiv
    two stays spanned -52,588..+52,711 h in producer staging
    and their hourly SOFA grids tripped the sep3 replay bound). AUMC already
    quarantines at the loader layer; the native-v2 publisher independently
    enforces the same window, so pre-clipped staging stays
    publication-identical for point modules while hourly grids can no
    longer expand across decades. Phenotype lookbacks (e.g. kdigo 168 h)
    arrive via ``allowed_pre_hours`` and are honoured, never widened here.
    """

    event_hours = pd.to_numeric(event_hours, errors="coerce")
    upper_hours = pd.to_numeric(upper_hours, errors="coerce")
    if db_label == "MIMIC":
        from .window_expansion import clip_episode_windows

        windows = clip_episode_windows(frame, start=event_hours, upper=upper_hours,
                                       lower=-allowed_pre_hours, keep_post_discharge=keep_post_discharge)
        if windows is not None:
            return windows
    # The one window rule shared with the DuckDB pre-floor filter: both
    # bounds inclusive, decided with the decimal-threshold helpers.
    from ..utils.icu_window import outside_episode

    invalid = outside_episode(
        event_hours,
        lower_hours=-float(allowed_pre_hours),
        upper_hours=upper_hours.to_numpy(dtype="float64"),
        keep_post_discharge=keep_post_discharge,
    ).to_numpy()
    excluded = int(invalid.sum())
    if excluded:
        logger.warning(
            "dropping %d %s row(s) outside the ICU episode "
            "(%gh pre-ICU history; 24h post-discharge allowance)",
            excluded,
            db_label,
            allowed_pre_hours,
        )
        return frame.loc[~invalid].copy()
    return frame


def _definition_has_runtime_dependencies(definition: object) -> bool:
    return bool(
        getattr(definition, "sub_concepts", None)
        or getattr(definition, "depends_on", None)
        or getattr(definition, "callback", None)
    )


def _availability_table_stats(
    table: object,
    concept_name: str,
) -> tuple[Optional[int], bool]:
    if hasattr(table, "data"):
        frame = table.data
        value_col = getattr(table, "value_column", None) or concept_name
    elif isinstance(table, pd.DataFrame):
        frame = table
        value_col = concept_name
    else:
        return None, False

    n_rows = len(frame)
    if n_rows == 0:
        return 0, False

    if value_col in frame.columns:
        return n_rows, bool(frame[value_col].notna().any())
    if concept_name in frame.columns:
        return n_rows, bool(frame[concept_name].notna().any())
    return n_rows, False


def _build_availability_record(
    *,
    concept_name: str,
    definition: object,
    database: str,
    table: object,
    availability_context: _AvailabilityLoadContext,
) -> ConceptAvailabilityRecord:
    recorded = table_availability(table, concept_name)
    if recorded is not None and recorded.status != "blocked":
        return recorded
    n_rows, has_present_value = _availability_table_stats(table, concept_name)
    if recorded is not None and not has_present_value:
        return recorded
    sources_defined = availability_context.sources_for(concept_name)
    missing_tables = availability_context.missing_for(concept_name)

    if (
        not has_present_value
        and not sources_defined
        and not _definition_has_runtime_dependencies(definition)
    ):
        reason = "unmapped"
        note = "No source is defined for this concept/database pair."
    elif (
        sources_defined
        and missing_tables
        and set(missing_tables) >= set(sources_defined)
        and not has_present_value
    ):
        reason = "source_unavailable"
        note = "All defined source tables were unavailable at load time."
    elif not has_present_value:
        reason = "data_missing"
        note = "Source mapping exists and loaded, but no usable values were present."
    else:
        reason = "mapped_present"
        note = None

    if dropped := getattr(getattr(table, "data", table), "attrs", {}).get("unparseable_urine_clocks"):
        note = f"{note + ' ' if note else ''}Excluded {dropped} urine rows with unparseable clocks."
    return ConceptAvailabilityRecord(
        concept=concept_name,
        database=database,
        reason=reason,  # type: ignore[arg-type]
        n_rows=n_rows,
        sources_defined=sources_defined,
        missing_tables=missing_tables,
        note=note,
    )


def _is_nullable_status_source(concept_name: str, source: ConceptSource) -> bool:
    """Only source-bound dense statuses retain explicit unknown rows."""
    return source.callback in DENSE_STATUS_BINDINGS or (
        concept_name == "death_during_case" and source.callback == "sic_case_landmark_fields"
    )


def _normalize_patient_ids_for_cache(patient_ids: Optional[Iterable[object]]) -> Optional[object]:
    """Normalize patient identifiers for stable cache keys."""
    if patient_ids is None:
        return None

    if isinstance(patient_ids, Mapping):
        normalized: Dict[str, object] = {}
        for key in sorted(patient_ids):
            value = patient_ids[key]
            if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
                normalized[str(key)] = sorted(list(value))
            else:
                normalized[str(key)] = value
        return normalized

    if isinstance(patient_ids, (set, frozenset)):
        return sorted(list(patient_ids))

    if isinstance(patient_ids, Iterable) and not isinstance(patient_ids, (str, bytes)):
        return sorted(list(patient_ids))

    return patient_ids


def _is_patient_id_filter_column(column: object, effective_id_var: Optional[str] = None) -> bool:
    """Return whether a filter column represents patient/stay identifiers."""
    if column is None:
        return False

    column_str = str(column)
    if effective_id_var and column_str == effective_id_var:
        return True

    return column_str.lower() in {
        "subject_id",
        "stay_id",
        "hadm_id",
        "icustay_id",
        "patientunitstayid",
        "admissionid",
        "patientid",
        "caseid",
        "case_id",
    }


from .window_expansion import (  # noqa: E402
    expand_wintbl_vectorized as _expand_wintbl_vectorized,
)


# --------------------------------------------------------------------------
# Data-class schema (extracted to concept_schema.py 2026-05-17, Phase 1).
# Re-exported below so ``from easyicu.concept import ConceptSource`` etc.
# keeps working. Edit the schema in concept_schema.py, not here.
# --------------------------------------------------------------------------
from .schema import (  # noqa: F401
    Concept,
    ConceptDefinition,
    ConceptDictionary,
    ConceptSource,
)
from .errors import (  # noqa: F401
    ConceptError,
    ConceptExtractionUnavailable,
)
from .relative_time import coerce_mixed_time_column
from .aggregation_route import duckdb_aggregation_enabled, note_duckdb_route
from .minute_resolution import (
    SICDB_MINUTE_COLUMNS,
    SICDB_RECEIPT_ATTR,
    active_minute_rate_grid,
    expand_sicdb_minute_rows,
    minute_rate_grid,
    minute_resolution_requested,
    sicdb_minute_rows_apply,
)




# 从 utils 导入统一的 hash 函数，避免循环导入
from ..utils import compute_patient_ids_hash as _compute_patient_ids_hash


# --------------------------------------------------------------------------
# In-memory cache budget (PC safety)
#
# The resolver caches raw source tables and per-concept results between
# loads (see keep_cache / _keep_cache_between_calls). On a 94K-patient
# export a single cached table can be tens of GB; without a bound the
# caches OOM 8-16GB consumer machines. All cache writes route through
# ConceptResolver._bounded_cache_store, which evicts least-recently-used
# entries once the byte budget is exceeded.
# --------------------------------------------------------------------------
_CACHE_BUDGET_ENV = "EASYICU_CACHE_BUDGET_MB"
_CACHE_BUDGET_DEFAULT_FRACTION = 0.25
_CACHE_BUDGET_LOW_MEMORY_HOST_BYTES = 24 * 1024 ** 3
_CACHE_BUDGET_LOW_MEMORY_BYTES = 512 * 1024 ** 2
_CACHE_BUDGET_FALLBACK_BYTES = _CACHE_BUDGET_LOW_MEMORY_BYTES


def _resolve_cache_budget_bytes() -> Optional[int]:
    """Byte budget for the resolver's in-memory caches.

    ``EASYICU_CACHE_BUDGET_MB`` > 0 pins the budget; <= 0 disables the
    bound entirely (legacy unbounded behaviour). Default: 512MB on hosts
    with at most 24GB RAM, otherwise 25% of physical RAM. The conservative
    fallback is also 512MB when host capacity cannot be established.
    """
    raw = os.environ.get(_CACHE_BUDGET_ENV)
    if raw is not None:
        try:
            value = float(raw)
        except ValueError:
            value = None
        if value is not None:
            if value <= 0:
                return None
            return int(value * 1024 * 1024)
    try:
        import psutil

        total = int(psutil.virtual_memory().total)
        if total <= _CACHE_BUDGET_LOW_MEMORY_HOST_BYTES:
            return _CACHE_BUDGET_LOW_MEMORY_BYTES
        return int(total * _CACHE_BUDGET_DEFAULT_FRACTION)
    except Exception:
        return _CACHE_BUDGET_FALLBACK_BYTES


def _estimate_cached_bytes(value: object) -> int:
    """Approximate resident bytes of a cached table or DataFrame.

    ``memory_usage(deep=True)`` walks every object cell (minutes on
    100M-row frames), so object-dtype columns are extrapolated from a
    about 1,020-row sample instead.
    """
    frame = getattr(value, "data", value)
    if not isinstance(frame, pd.DataFrame):
        return 1024
    try:
        total = int(frame.memory_usage(index=True, deep=False).sum())
        n_rows = len(frame)
        obj_cols = [c for c in frame.columns if frame[c].dtype == object]
        if obj_cols and n_rows:
            k = min(1024, n_rows)
            sample = frame[obj_cols].head(k)
            deep = int(sample.memory_usage(index=False, deep=True).sum())
            shallow = int(sample.memory_usage(index=False, deep=False).sum())
            total += int(max(0, deep - shallow) * (n_rows / k))
        return max(total, 1)
    except Exception:
        return 1024


def _requested_dependency_overlap(
    dictionary: ConceptDictionary,
    concept_names: Iterable[str],
) -> List[str]:
    """Return requested concepts that are dependencies of another request.

    Resolving an ancestor and one of its requested descendants concurrently
    duplicates the descendant's full source scan before either thread can
    populate the resolver cache. Keep independent concepts parallel, but
    serialize a dependency-overlapping request so the existing cache can be
    reused safely.
    """

    names = list(dict.fromkeys(concept_names))
    requested = set(names)
    overlap: set[str] = set()

    for root in names:
        visited: set[str] = set()
        stack = [root]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            definition = dictionary.get(current)
            if definition is None:
                continue
            dependencies = list(definition.depends_on or [])
            dependencies.extend(definition.sub_concepts or [])
            for dependency in dependencies:
                if dependency != root and dependency in requested:
                    overlap.add(dependency)
                if dependency not in visited:
                    stack.append(dependency)

    return sorted(overlap)



def _merge_eicu_time_columns(combined: pd.DataFrame, time_columns) -> tuple:
    """Merge the eICU source offsets of a multi-table concept into 'charttime'.

    Each source keeps its own offset column; a source whose loader already
    named its time 'charttime' (an empty bucketed aggregate) joins the merge.
    Renaming another offset onto it made two 'charttime' columns and the empty
    one won: eICU monitor etco2 lost every row (2026-11-04 audit round 3).
    The column with the most values leads; the others fill its gaps.
    """
    candidates = [col for col in combined.columns if col in time_columns or col == 'charttime']
    if not candidates:
        return combined, False
    candidates = sorted(candidates, key=lambda col: combined[col].notna().sum(), reverse=True)
    if candidates == ['charttime']:
        return combined, False
    merged_time = combined[candidates[0]]
    for column in candidates[1:]:
        merged_time = merged_time.fillna(combined[column])
    combined = combined.drop(columns=candidates)
    combined['charttime'] = merged_time
    return combined, True

def _batch_stay_scope(patient_ids) -> Optional[tuple[str, frozenset]]:
    """``(id column, stays)`` of a ``{id_col: ids}`` batch filter, else None."""
    if isinstance(patient_ids, Mapping) and len(patient_ids) == 1:
        column, ids = next(iter(patient_ids.items()))
        if ids is not None:
            return str(column), frozenset(ids)
    return None


class RawConceptLoadError(RuntimeError):
    """``get_raw_concept`` could not return the concept's raw table.

    Reasons ``raw_concept_load_failed`` (the load raised) and
    ``raw_concept_not_a_table`` (the load returned no table). A caller never
    receives None in place of the raw rows (delta12t N-RAW-NONE).
    """

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {message}")


def _in_binding_unit(method):
    """Run ``load_concepts`` inside the run's binding unit (Codex delta8c).

    A top-level call joins the active unit (an extraction run, or the
    loader's public call) or opens its own, before anything can read a
    stay-origin table. The same ``finally`` that closes the unit restores
    the call's depth and owner state on every exit path. An exception
    before the method's own ``try`` (a preload) therefore never leaves the
    next call looking nested (D8C-RECOVERY-OWNER). A nested call must find
    its outer call's live unit, and refuses otherwise.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        from ..resolver_errors import ResolverBusyError, ResolverCallClosed
        from ..resolver_pool import resolver_pool_config
        from ..storage_binding import UnitHold, active_unit, binding_unit, release_unit, retain_unit
        from .stay_tables import StayTableUnbound

        calls = _RESOLVER_CALLS.get()
        previous_role = _TOP_CALL.get()
        record = next((call for call in calls if call.resolver_id == id(self)), None)
        if record is not None:
            # Nested: recursion, or a concept worker run in the call's copied
            # context. It joins the call as one more user and must find the
            # call still open and its live unit (D27-SCOPE-LIFETIME).
            entry = object()
            unit = UnitHold(active_unit())
            try:
                if not record.guard.join(record, entry):
                    raise ResolverCallClosed("copied context")
                if not retain_unit(unit):
                    raise StayTableUnbound("load_concepts")
                _TOP_CALL.set(None)
                return method(self, *args, **kwargs)
            finally:
                try:
                    _TOP_CALL.set(previous_role)
                finally:
                    try:
                        release_unit(unit)
                    except BaseException:
                        # The interrupt may land before or during release. This
                        # retry can only remove this entry's own storage hold.
                        release_unit(unit)
                        raise
                    finally:
                        record.guard.leave(record, entry)
        # A top-level call in this context. The resolver's per-call state
        # (depth, batch scope, request caches) is per instance, so one
        # top-level call runs at a time (B-STAY-SCOPE). Another context's
        # call is refused at once, never made to wait: a plain thread-pool
        # worker re-entering the resolver while the call holding it waits
        # for that worker would wait forever (B18-REENTRY-DEADLOCK). The
        # record exists before the guard is taken and the ``finally`` checks
        # who actually holds it, so an interrupt anywhere after the take
        # still releases it (D27-LOCK-CANCEL). The guard is released when
        # the call AND every joined worker have left.
        guard = _call_guard(self)
        record = _ResolverCall(guard, self)
        try:
            if not guard.enter(record):
                raise ResolverBusyError(id(self))
            if getattr(self, "_load_depth", 0):
                # No call of this resolver is live (this context holds its
                # guard), yet it looks nested: the outer call and its unit are
                # gone. Refuse rather than run unbound (D8C-RECOVERY-OWNER).
                raise StayTableUnbound("load_concepts")
            _RESOLVER_CALLS.set(calls + (record,))
            _TOP_CALL.set(record)
            with binding_unit():
                try:
                    return method(self, *args, **kwargs)
                finally:
                    # The call ends with its joined workers: no new joins, and
                    # a bounded wait for those already in (D35-JOIN-DEADLINE).
                    # On a timeout or an interrupt the depth, unit, caches and
                    # guard stay as they are; the last user to leave finishes
                    # the call (``_ResolverCall.finish``, D35-JOIN-CANCEL-DEPTH).
                    guard.close_and_wait(record, resolver_pool_config()["wait_seconds"])
        finally:
            try:
                _RESOLVER_CALLS.set(calls)
            finally:
                try:
                    _TOP_CALL.set(previous_role)
                finally:
                    try:
                        if guard.call is record:
                            self._clear_request_state()  # this thread, even after a preload fails
                    finally:
                        guard.leave(record, record)

    return wrapper


class _ResolverCall:
    """One top-level call of one resolver; its users are the call and its joined workers."""

    __slots__ = ("guard", "resolver", "resolver_id", "users", "closed", "finishing")

    def __init__(self, guard: "_CallGuard", resolver) -> None:
        self.guard = guard
        self.resolver = resolver
        self.resolver_id = id(resolver)
        self.users = {self}  # the call itself; joined workers add their own entries
        self.closed = False
        self.finishing = False

    def finish(self) -> None:
        """Only the last user resets depth and ends this top-level record, once."""
        resolver = self.resolver
        with resolver._cache_lock:
            resolver._load_depth = 0
        resolver._end_top_level_load()


class _CallGuard:
    """Which call holds a resolver. Taking it is one store; release follows the holder."""

    __slots__ = ("mutex", "changed", "call", "after")

    def __init__(self) -> None:
        self.mutex = Lock()
        self.changed = Condition(self.mutex)
        self.call: Optional[_ResolverCall] = None
        self.after: list = []

    def enter(self, record: _ResolverCall) -> bool:
        with self.mutex:
            if self.call is not None:
                return False
            self.call = record
            return True

    def join(self, record: _ResolverCall, entry) -> bool:
        with self.mutex:
            if self.call is not record or record.closed:
                return False
            record.users.add(entry)
            return True

    def close_and_wait(self, record: _ResolverCall, wait_seconds: float) -> None:
        """Close the call to new joins; wait (bounded) for the workers already joined."""
        from ..resolver_errors import ResolverJoinTimeout

        deadline = time.monotonic() + wait_seconds
        with self.mutex:
            if self.call is not record:
                return
            record.closed = True
            while record.users - {record}:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResolverJoinTimeout(len(record.users - {record}), wait_seconds)
                self.changed.wait(remaining)

    def leave(self, record: _ResolverCall, entry) -> None:
        with self.mutex:
            if self.call is not record:
                return  # this record never held the guard (busy) or already left
            record.users.discard(entry)
            self.changed.notify_all()
            if entry is record:
                record.closed = True
            if not (record.closed and not record.users) or record.finishing:
                return
            record.finishing = True
        try:
            record.finish()  # the guard stays held until the cleanup is done
        finally:
            with self.mutex:
                self.call = None
                after, self.after = self.after, []
                self.changed.notify_all()
            for callback in after:
                callback()

    def defer(self, callback) -> bool:
        """Run ``callback`` when the running call ends; False if none is running."""
        with self.mutex:
            if self.call is None:
                return False
            self.after.append(callback)
            return True


_CALL_GUARDS_GUARD = Lock()


def _call_guard(resolver) -> _CallGuard:
    guard = resolver.__dict__.get("_call_guard")
    if guard is None:  # a resolver built without __init__ (copies, test doubles)
        with _CALL_GUARDS_GUARD:
            guard = resolver.__dict__.setdefault("_call_guard", _CallGuard())
    return guard


def resolver_is_idle(resolver) -> bool:
    """Whether this resolver has finished its call and all shared cleanup."""
    guard = _call_guard(resolver)
    with guard.mutex:
        return guard.call is None


def defer_until_resolver_idle(resolver, callback) -> bool:
    """For the resolver pool: return a leased resolver only after its call ends."""
    return _call_guard(resolver).defer(callback)


# The resolver calls running in this context (``_ResolverCall`` records).
# Threads a call starts in a copied context see them, so their calls nest.
_RESOLVER_CALLS: contextvars.ContextVar = contextvars.ContextVar(
    "easyicu_resolver_calls", default=()
)


# The role of the current wrapper invocation, independent of shared body depth.
# A copied-context worker joins the record but never becomes its top-level owner.
_TOP_CALL: contextvars.ContextVar = contextvars.ContextVar("easyicu_top_call", default=None)


class ConceptResolver:
    """Resolve concept definitions into concrete tabular data."""

    def __init__(
        self,
        dictionary: ConceptDictionary,
        cache_dir: Optional[Path] = None,
        *,
        use_pickle: bool = False,
    ) -> None:
        self.dictionary = dictionary
        # Cache for icustays table to avoid repeated loading
        self._icustays_cache: Optional[pd.DataFrame] = None
        # Cache for ID mappings (stay_id <-> subject_id)
        self._id_mapping_cache: Optional[pd.DataFrame] = None
        # Cache for loaded tables to avoid repeated loading
        # Key: (table_name, frozenset(patient_ids), frozenset(filters))
        self._table_cache: Dict[tuple, pd.DataFrame] = {}
        self._cache_lock = RLock()
        self._concept_cache: Dict[str, ICUTable] = {}
        # 🚀 新增：概念数据缓存（避免重复加载相同概念，如urine）
        # Key: (concept_name, patient_ids_hash, interval, aggregate)
        self._concept_data_cache: Dict[tuple, pd.DataFrame] = {}
        # 🆕 原始数据缓存：回调函数和重复聚合重建都可复用
        # Key: (concept_name, patient_ids_hash, agg_token)
        # Legacy key: (concept_name, patient_ids_hash)
        self._raw_concept_cache: Dict[tuple, ICUTable] = {}
        # Grid of each raw entry: key -> (weakref to the stored table, grid).
        self._raw_concept_grid: Dict[tuple, tuple] = {}
        # 🚀 预聚合缓存：存储 change_interval 之前的原始数据
        # Key: (concept_name, patient_ids_hash)
        # Value: dict with temp_table, interval, fill_missing, fill_method, skip_ci
        self._pre_agg_cache: Dict[tuple, dict] = {}
        # 多线程支持：使用线程局部存储避免循环依赖误报
        self._thread_local = thread_local()
        # 🔧 嵌套调用深度跟踪：防止递归概念的内部调用清除缓存
        self._load_depth = 0
        # One top-level ``load_concepts`` at a time per resolver (_in_binding_unit).
        self._call_guard = _CallGuard()
        # ⚡ PERF: 跨模块缓存复用模式 — 保留 raw/table 缓存在 top-level 调用间
        self._keep_cache_between_calls = False
        # 💾 PC safety: byte budget + LRU accounting shared by the caches above.
        # Keys are (role, cache_key) in insertion/recency order; oldest entries
        # are evicted first once _cache_total_bytes exceeds the budget.
        self._cache_budget_bytes = _resolve_cache_budget_bytes()
        self._cache_entry_bytes: "OrderedDict[tuple, int]" = OrderedDict()
        self._cache_total_bytes = 0
        self._cache_evictions = 0
        self.cache_dir = cache_dir if cache_dir else None
        # The cross-call disk cache stores ICUTable subclasses (IdTbl/TsTbl/
        # WinTbl) whose type and metadata do not survive a plain parquet round
        # trip, so its only serializer is pickle — and pickle.load executes the
        # payload before anything gets to inspect it. ``easyicu.api``'s cache
        # already states the rule for that: pickle is a trusted-local
        # compatibility opt-in (``use_pickle`` defaults to ``False``), never
        # the default, because a cache directory can be shared, synced or
        # written by another process. ``easyicu.api`` additionally HMAC-signs
        # its ``.trusted.pkl`` entries (``EASYICU_CACHE_HMAC_KEY`` +
        # ``.trusted.pkl.hmac`` sidecar, verified on read); this resolver-level
        # cache has no HMAC sidecar yet, so ``use_pickle=True`` here still
        # means a fully controlled local directory only.
        #
        # This cache read the same rule and then ignored it: it gated on
        # ``cache_dir`` alone. Setting a cache directory is not consent to
        # deserialize arbitrary objects out of it, so the opt-in is now
        # explicit and separate. Without it a ``cache_dir`` simply gets no
        # disk cache; there is no safe serializer at this layer to fall back
        # to, and silently caching through an unsafe one is the failure mode
        # being removed.
        self.use_pickle = bool(use_pickle)
        if self.cache_dir is not None and not self.use_pickle:
            logger.warning(
                "ConceptResolver cache_dir=%s is set without use_pickle=True; "
                "the cross-call disk cache stays disabled. Pass "
                "use_pickle=True only for a cache directory you fully "
                "control — loading one writes arbitrary code execution into "
                "this process.",
                self.cache_dir,
            )
        self.cache_schema_version = "1"
        self.dictionary_signature = self._compute_dictionary_signature()

    def _active_requested_result(
        self,
        concept_name: str,
        cache_key: tuple,
    ) -> Optional[ICUTable]:
        """Return a result already owned by the active top-level request.

        The bounded cache may correctly refuse a large component, but when the
        same component is also a requested output its frame must remain alive
        for the final merge anyway.  Reuse that existing owner reference
        instead of reading and calculating it again.  This request-local map
        is deliberately separate from the byte-budgeted reusable caches: it
        owns no extra copy and is cleared at the top-level call boundary.
        """

        requested = getattr(self._thread_local, "requested_names", None)
        results = getattr(self._thread_local, "requested_results", None)
        if requested is None or results is None or concept_name not in requested:
            return None
        return results.get(cache_key)

    def _remember_active_requested_result(
        self,
        concept_name: str,
        cache_key: tuple,
        result: ICUTable,
    ) -> None:
        """Keep one zero-copy reference for a requested recursive dependency."""

        requested = getattr(self._thread_local, "requested_names", None)
        results = getattr(self._thread_local, "requested_results", None)
        if requested is not None and results is not None and concept_name in requested:
            results[cache_key] = result

    def available_concepts(self) -> List[str]:
        return sorted(self.dictionary.keys())

    def _compute_dictionary_signature(self) -> str:
        # Every field of every definition: a changed bound, unit, interval or
        # lookback must miss the disk cache (11-03 review: only callbacks,
        # aggregates, sub-concepts and sources were signed).
        from .definition_identity import definition_fingerprint

        return definition_fingerprint(self.dictionary)

    def clear_table_cache(self, keep_concept_cache: bool = False) -> None:
        """Clear cached source tables.
        
        Args:
            keep_concept_cache: If True, only clear table cache but preserve concept data cache.
                              This is useful for batch loading multiple concepts where shared
                              sub-concepts can benefit from caching.
        """
        with self._cache_lock:
            self._table_cache.clear()
            self._concept_cache.clear()
            if not keep_concept_cache:
                self._concept_data_cache.clear()  # 🚀 清除概念数据缓存
                self._clear_raw_concept_cache()   # 🆕 清除原始数据缓存
                self._pre_agg_cache.clear()        # 🆕 清除预聚合缓存
                self._drop_cache_accounting()
            else:
                self._drop_cache_accounting('table', 'concept')
            # 清除 rgx_itm DISTINCT 缓存
            if hasattr(self, '_rgx_distinct_cache'):
                self._rgx_distinct_cache.clear()
            # 清除当前线程的inflight集合
            if hasattr(self._thread_local, 'inflight'):
                self._thread_local.inflight.clear()

    def clear(self) -> None:
        """Alias for clear_table_cache, used by CacheManager."""
        self.clear_table_cache(keep_concept_cache=False)

    # ------------------------------------------------------------------
    # Bounded-cache plumbing (see _resolve_cache_budget_bytes above).
    # Every write to the four in-memory caches goes through
    # _bounded_cache_store; reads call _cache_touch to keep LRU order.
    # ------------------------------------------------------------------

    def _cache_role_dict(self, role: str) -> dict:
        return {
            'table': self._table_cache,
            'raw': self._raw_concept_cache,
            'data': self._concept_data_cache,
            'concept': self._concept_cache,
        }[role]

    def _cache_touch(self, role: str, key: object) -> None:
        """Mark a cache entry as recently used (moves it to the LRU tail)."""
        with self._cache_lock:
            entry = (role, key)
            if entry in self._cache_entry_bytes:
                self._cache_entry_bytes.move_to_end(entry)

    def _bounded_cache_store(
        self,
        role: str,
        key: object,
        value: object,
        *,
        charge_bytes: Optional[int] = None,
    ) -> bool:
        """Store into an in-memory cache, evicting LRU entries over budget.

        Returns False (and does not cache) when the value alone exceeds the
        whole budget — holding it is exactly the OOM the budget prevents;
        readers then fall back to the pushdown-optimized disk path.
        ``charge_bytes=0`` is used for alias keys that reference an object
        already accounted for under another key.
        """
        with self._cache_lock:
            size = _estimate_cached_bytes(value) if charge_bytes is None else int(charge_bytes)
            budget = self._cache_budget_bytes
            if budget is not None and size > budget:
                self._evict_cache_entry(role, key)
                return False
            old = self._cache_entry_bytes.pop((role, key), None)
            if old is not None:
                self._cache_total_bytes -= old
            self._cache_role_dict(role)[key] = value
            self._cache_entry_bytes[(role, key)] = size
            self._cache_total_bytes += size
            if budget is not None:
                while self._cache_total_bytes > budget and len(self._cache_entry_bytes) > 1:
                    oldest = next(iter(self._cache_entry_bytes))
                    if oldest == (role, key):
                        break
                    self._evict_cache_entry(*oldest)
            return True

    def _evict_cache_entry(self, role: str, key: object) -> None:
        with self._cache_lock:
            size = self._cache_entry_bytes.pop((role, key), None)
            if size is not None:
                self._cache_total_bytes -= size
                self._cache_evictions += 1
            self._cache_role_dict(role).pop(key, None)
            if role == 'raw':
                self.__dict__.get('_raw_concept_grid', {}).pop(key, None)

    def _clear_raw_concept_cache(self) -> None:
        """Empty the raw cache and the grid recorded for each entry together."""
        with self._cache_lock:
            self._raw_concept_cache.clear()
            self.__dict__.get('_raw_concept_grid', {}).clear()

    def _drop_cache_accounting(self, *roles: str) -> None:
        """Forget accounting for roles whose dicts were cleared wholesale."""
        with self._cache_lock:
            if not roles:
                self._cache_entry_bytes.clear()
                self._cache_total_bytes = 0
                return
            for entry in [e for e in self._cache_entry_bytes if e[0] in roles]:
                self._cache_total_bytes -= self._cache_entry_bytes.pop(entry)

    def drop_source_caches(self) -> None:
        """Clear the raw source caches (table + raw concept) with accounting.

        Used by api.keep_cache() on context exit; keeps the other caches
        untouched to preserve its historical semantics.
        """
        with self._cache_lock:
            self._table_cache.clear()
            self._clear_raw_concept_cache()
            self._drop_cache_accounting('table', 'raw')

    @staticmethod
    def _ensure_requested_concept_columns(
        df: pd.DataFrame,
        concept_names: Iterable[str],
        *,
        materialize_missing: bool = True,
        value_dtypes: Optional[Mapping[str, object]] = None,
        logical_names: Iterable[str] = (),
    ) -> pd.DataFrame:
        """Keep merged value types and missing values stable through Parquet.

        Extraction can defer structural all-null columns to its Arrow writer.
        That avoids allocating one dense pandas block per unavailable concept
        across millions of rows while preserving the public API default.
        Sparse numpy booleans become object columns after alignment; use the
        nullable boolean type so Parquet cannot change their NaN to None.
        """
        if not isinstance(df, pd.DataFrame):
            return df
        if df.empty:
            return df
        out = df
        for name in concept_names:
            if name in df.columns:
                values = df[name]
                if values.dtype != object:
                    continue
                boolean_producer = (
                    value_dtypes is not None
                    and pd.api.types.is_bool_dtype(value_dtypes.get(name))
                )
                # A declared logical concept is boolean in every batch,
                # including one whose cells happen to be all missing.
                if not (boolean_producer or name in logical_names):
                    continue
                from .value_kind import coerce_declared_values

                values = coerce_declared_values(values, "logical")
            elif not materialize_missing:
                continue
            elif name in logical_names:
                values = pd.Series(pd.NA, index=df.index, dtype="boolean")
            elif value_dtypes is not None and name in value_dtypes:
                dtype = value_dtypes[name]
                if pd.api.types.is_bool_dtype(dtype):
                    dtype = "boolean"
                values = pd.Series(dtype=dtype).reindex(df.index)
            else:
                values = pd.Series(pd.NA, index=df.index, dtype="object")
            if out is df:
                out = df.copy(deep=False)
            out[name] = values
        return out

    def load_callback_inputs(
        self,
        parent: str,
        names: Iterable[str],
        data_source: 'ICUDataSource',
        patient_ids: Optional[Union[FrozenSet, Dict, List]],
        interval: Optional[pd.Timedelta],
    ) -> Dict[str, ICUTable]:
        """Load standard-recursion inputs a concept callback did not receive.

        Contract: only for sub-concepts the recursive loader would have passed
        to ``parent`` but did not (for example on a warm-cache path). The
        aggregation is ``_build_sub_aggregate`` of the parent's aggregate and
        the grid is the parent's own interval, else the requested one, so such
        an input matches what ``_load_recursive_concept`` gives a cold load
        (B-CACHE-WARMTH; ricu's ``collect_dots(concepts, interval, ...)``).
        It is not a general loader: inputs outside the parent's standard
        recursion, other grids or other aggregations need their own owner.
        """
        names = list(names)
        definition = self.dictionary.get(parent)
        aggregate = self._build_sub_aggregate(
            definition.aggregate if definition is not None else None, names,
        )
        grid = (
            definition.interval
            if definition is not None and definition.interval is not None
            else interval
        )
        loaded = self.load_concepts(
            names,
            data_source,
            merge=False,
            aggregate=aggregate,
            patient_ids=patient_ids,
            interval=grid,
            r_compatible=False,
            concept_workers=1,
            verbose=False,
        )
        if isinstance(loaded, dict):
            return loaded
        return {names[0]: loaded}

    def _declared_logical_names(self, names: Iterable[str], data_source) -> set:
        """Requested dictionary concepts whose declared value kind is logical."""
        from .value_kind import declared_value_kind

        database = getattr(getattr(data_source, "config", None), "name", "")
        logical = set()
        for name in names:
            definition = self.dictionary.get(name)
            if definition is not None and declared_value_kind(definition, database=database) == "logical":
                logical.add(name)
        return logical

    def get_raw_concept(
        self,
        concept_name: str,
        data_source: 'ICUDataSource',
        patient_ids: Optional[Union[FrozenSet, Dict, List]] = None,
    ) -> ICUTable:
        """获取概念的原始数据（不带时间对齐），使用缓存避免重复加载。
        
        这个方法用于回调函数中需要获取原始时间的场景。
        """
        # 🔧 使用统一的 hash 函数
        patient_ids_hash = _compute_patient_ids_hash(patient_ids)

        with self._cache_lock:
            cached, grid = self._raw_cache_lookup(
                concept_name,
                patient_ids_hash,
                aggregator=None,
                allow_aggregated=False,
            )
            # Raw rows only: an entry a gridded load or the recursive
            # pre-cache stored on a grid, or one of unknown grid, is a miss
            # (B-CACHE-REVERSE, delta12t N-MARKER-COPY).
            if self._raw_entry_serves(cached, grid, None):
                return cached.copy() if hasattr(cached, 'copy') else cached

        # Cold: the same ungridded, unaggregated table a hit returns, as an
        # ICUTable (r_compatible=False), never None (delta12t N-RAW-NONE).
        try:
            loaded = self.load_concepts(
                [concept_name],
                data_source,
                merge=False,
                aggregate=False,
                interval=None,
                patient_ids=patient_ids,
                align_to_admission=True,
                r_compatible=False,
                concept_workers=1,
                verbose=False,
            )
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            # Callers would otherwise fall back to aggregated data, a
            # different reading of the concept (lead-r13 sweep).
            raise RawConceptLoadError(
                "raw_concept_load_failed",
                f"{concept_name} ({type(exc).__name__}: {exc})",
            ) from exc
        result = loaded.get(concept_name) if isinstance(loaded, dict) else loaded
        if not isinstance(getattr(result, "data", None), pd.DataFrame):
            raise RawConceptLoadError(
                "raw_concept_not_a_table",
                f"{concept_name}: the raw load returned {type(result).__name__}",
            )
        with self._cache_lock:
            self._store_raw_concept_cache(
                concept_name,
                patient_ids_hash,
                result,
                aggregator=None,
                store_legacy=True,
                grid=None,
            )
        return result.copy() if hasattr(result, 'copy') else result

    @staticmethod
    def _normalize_raw_cache_aggregator(aggregator: object) -> str:
        """Normalize aggregator value for raw cache keys."""
        if aggregator in (None, False):
            return "__raw__"
        return str(aggregator)

    def _raw_cache_key(
        self,
        concept_name: str,
        patient_ids_hash: object,
        aggregator: object,
        cache_scope: object = None,
    ) -> tuple:
        key = (
            concept_name,
            patient_ids_hash,
            self._normalize_raw_cache_aggregator(aggregator),
        )
        return key if cache_scope is None else (*key, cache_scope)

    @staticmethod
    def _pre_admission_hours_from_kwargs(
        kwargs: Optional[Mapping[str, object]],
    ) -> Optional[float]:
        """Return a validated phenotype-specific pre-ICU history window."""

        if not kwargs or kwargs.get("_pre_admission_hours") is None:
            return None
        try:
            hours = float(kwargs["_pre_admission_hours"])
        except (TypeError, ValueError) as exc:
            raise ValueError("_pre_admission_hours must be a finite non-negative number") from exc
        if not np.isfinite(hours) or hours < 0:
            raise ValueError("_pre_admission_hours must be a finite non-negative number")
        return hours

    @classmethod
    def _raw_cache_scope(cls, kwargs: Optional[Mapping[str, object]]) -> object:
        hours = cls._pre_admission_hours_from_kwargs(kwargs)
        scope = None if hours is None else ("pre_admission_hours", hours)
        if kwargs and "vent_definition" in kwargs:
            scope = (scope, kwargs["vent_definition"])
        if kwargs and (pins := kwargs.get("_definition_version_pins")):
            scope = (scope, pins)
        scope = (scope, "raw_age") if kwargs and kwargs.get("raw_age") else scope
        if kwargs and kwargs.get("_native_source_channel"):
            scope = (scope, "native_source_channel")
        if kwargs and (clock := kwargs.get("_recursive_source_clock")):
            scope = (scope, ("recursive_source_clock", clock))
        if kwargs and kwargs.get('_preserve_sofa_score_grid', False):
            # A full-score respiratory table includes null time anchors that
            # must not be reused by a standalone respiratory request (or vice versa).
            return (scope, 'preserve_sofa_score_grid')
        return scope

    # The grid each raw-cache entry was loaded on is a field of the entry,
    # kept beside the cache in ``_raw_concept_grid``: key -> (weak reference to
    # the stored table, grid). None is an ungridded load, a Timedelta the load
    # (or recursive pre-cache) grid. A record for another object than the one
    # now under the key, or no record, is unknown; a table copy never carries
    # a grid it was not stored with (delta12t N-MARKER-COPY).
    _RAW_GRID_UNKNOWN = object()

    def _raw_entry_grid(self, key: tuple, table: object) -> object:
        record = getattr(self, "_raw_concept_grid", {}).get(key)
        if record is None or record[0]() is not table:
            return self._RAW_GRID_UNKNOWN
        return record[1]

    @classmethod
    def _raw_entry_serves(cls, entry: object, grid: object, interval: object) -> bool:
        """Whether a raw-cache entry stored on ``grid`` answers a request on ``interval``.

        Both directions are refused (Codex delta4 D4-NATIVE-CACHE and
        B-CACHE-REVERSE): an ungridded entry never answers a gridded request,
        and a gridded entry never answers an ungridded one (``get_raw_concept``
        or ``interval=None``), whose cold path returns the raw rows. An entry
        of unknown grid is a miss. A table without a time index carries no grid
        and answers any request. A miss loads cold; the cache only saves work.
        """
        if entry is None:
            return False
        if not (getattr(entry, "index_column", None) or getattr(entry, "index_var", None)):
            return True
        if grid is cls._RAW_GRID_UNKNOWN:
            return False
        declared = getattr(entry, "interval", None)
        declared = None if declared is None or pd.isna(declared) else pd.Timedelta(declared)
        grid = None if grid is None else pd.Timedelta(grid)
        if interval is None:
            return grid is None and declared is None
        # A gridded request needs the declared grid and the load grid to agree.
        return declared is not None and declared == pd.Timedelta(interval) and grid == declared

    def _raw_cache_lookup(
        self,
        concept_name: str,
        patient_ids_hash: object,
        aggregator: object,
        *,
        allow_aggregated: bool,
        cache_scope: object = None,
    ) -> tuple:
        """(table, grid) of the first raw entry in fallback order, else (None, unknown)."""
        keys = [
            self._raw_cache_key(
                concept_name, patient_ids_hash, aggregator, cache_scope
            )
        ]
        if allow_aggregated:
            keys.extend(
                [
                    self._raw_cache_key(
                        concept_name, patient_ids_hash, "auto", cache_scope
                    ),
                    self._raw_cache_key(
                        concept_name, patient_ids_hash, None, cache_scope
                    ),
                ]
            )
            if cache_scope is None:
                keys.append((concept_name, patient_ids_hash))
        # 🔧 FIX: allow_aggregated=False 时不退回到 None key 和 legacy 2-tuple
        # 否则特定聚合器请求会命中默认聚合的缓存

        seen = set()
        for key in keys:
            if key in seen:
                continue
            seen.add(key)
            cached = self._raw_concept_cache.get(key)
            if cached is not None:
                self._cache_touch('raw', key)
                return cached, self._raw_entry_grid(key, cached)
        return None, self._RAW_GRID_UNKNOWN

    def _raw_cache_entry_serves(self, interval: object, *args, **kwargs) -> tuple:
        """(table, serves) for a lookup: ``serves`` applies ``_raw_entry_serves``."""
        table, grid = self._raw_cache_lookup(*args, **kwargs)
        return table, self._raw_entry_serves(table, grid, interval)

    def _get_raw_concept_from_cache(
        self,
        concept_name: str,
        patient_ids_hash: object,
        aggregator: object,
        *,
        allow_aggregated: bool,
        cache_scope: object = None,
    ):
        """Lookup raw cache entries with backward-compatible fallback order."""
        return self._raw_cache_lookup(
            concept_name, patient_ids_hash, aggregator,
            allow_aggregated=allow_aggregated, cache_scope=cache_scope,
        )[0]

    def _record_raw_grid(self, key: tuple, table: object, grid: object) -> None:
        grids = self.__dict__.setdefault("_raw_concept_grid", {})
        if grid is self._RAW_GRID_UNKNOWN:
            grids.pop(key, None)
            return
        try:
            grids[key] = (weakref.ref(table), grid)
        except TypeError:  # not weak-referenceable: stays unknown, a miss
            grids.pop(key, None)

    def _store_raw_concept_cache(
        self,
        concept_name: str,
        patient_ids_hash: object,
        table: object,
        *,
        aggregator: object,
        store_legacy: bool = False,
        cache_scope: object = None,
        grid: object = _RAW_GRID_UNKNOWN,
    ) -> None:
        """Store raw cache entries without duplicating table objects.

        ``grid`` is the interval the table was loaded on (None: ungridded). It
        is recorded for each key the table is stored under, so every reader
        can refuse an entry from the other grid (``_raw_entry_serves``).
        """
        key = self._raw_cache_key(concept_name, patient_ids_hash, aggregator, cache_scope)
        stored = self._bounded_cache_store('raw', key, table)
        # A grid is recorded only for a table the cache now holds under the key.
        self._record_raw_grid(key, table, grid if stored else self._RAW_GRID_UNKNOWN)
        if store_legacy and cache_scope is None and stored:
            # Alias key to the same object — charge 0 bytes so the table is
            # not double-counted against the cache budget.
            alias = (concept_name, patient_ids_hash)
            alias_stored = self._bounded_cache_store('raw', alias, table, charge_bytes=0)
            self._record_raw_grid(alias, table, grid if alias_stored else self._RAW_GRID_UNKNOWN)

    def _get_inflight(self) -> set:
        """获取当前线程的inflight集合（线程安全）"""
        if not hasattr(self._thread_local, 'inflight'):
            self._thread_local.inflight = set()
        return self._thread_local.inflight

    def _should_fill_gaps(self, concept_name: str, definition: ConceptDefinition) -> bool:
        """Determine if fill_gaps should be applied.
        
        🔧 CRITICAL FIX 2025-02-14: R ricu's load_concepts does NOT call fill_gaps!
        fill_gaps is only called in specific callbacks (e.g., combine_callbacks, sofa).
        This function should almost always return False for normal concept loading.
        """
        # 🔧 R ricu behavior: fill_gaps is NOT part of load_concepts.
        # EasyICU was incorrectly applying fill_gaps during load, causing row inflation.
        # Example: crea had about 160 rows in R ricu but 2150 rows in EasyICU (filled to hourly grid).
        # Solution: Always return False for normal load_concepts.
        return False
    
    def _get_fill_method(self, concept_name: str, definition: ConceptDefinition) -> str:
        """Determine fill method for fill_gaps.
        
        Returns:
            - 'ffill': Forward fill for medication rate concepts (locf)
            - 'none': Only fill time points, do NOT fill values (keep NaN)
        """
        concept = concept_name.lower()
        
        # Medication rate concepts need locf (last observation carried forward)
        if concept.endswith('_rate') or concept.endswith('_equiv'):
            return 'ffill'
        
        # ⚠️ CRITICAL FIX: For urine/vent_ind, use 'none' to match ricu
        # ricu does NOT fill missing urine values with 0 - it keeps them as NaN
        # Only the time grid is filled, not the data values
        # This prevents false coverage (easyicu 100% vs ricu 2.74% for urine)
        
        # Default to none (only fill time grid, keep NaN for missing values)
        return 'none'
    
    def _expand_patient_ids(
        self, 
        patient_ids: Optional[Union[Dict[str, List], List]], 
        target_id_var: str,
        data_source: ICUDataSource,
        verbose: bool = False
    ) -> Optional[Dict[str, List]]:
        """自动扩展 patient_ids 以支持不同表的 ID 列
        
        如果用户只提供了 stay_id，但表需要 subject_id（或反之），
        自动查询 icustays 表获取映射关系。
        
        Args:
            patient_ids: 用户提供的患者ID（dict或list）
            target_id_var: 目标表需要的ID列名（如 'subject_id' 或 'stay_id'）
            data_source: 数据源
            verbose: 是否显示调试信息
            
        Returns:
            扩展后的 patient_ids 字典，包含所有必要的ID映射
            
        Examples:
            >>> # 用户只提供 stay_id
            >>> patient_ids = {'stay_id': [99000004]}
            >>> # 表需要 subject_id
            >>> expanded = _expand_patient_ids(patient_ids, 'subject_id', ds)
            >>> # 结果: {'stay_id': [99000004], 'subject_id': [99000005]}
        """
        if verbose and DEBUG_MODE:
            _debug('  🔍 _expand_patient_ids 被调用')
            _debug(f'     patient_ids: {patient_ids}')
            _debug(f'     target_id_var: {target_id_var}')
        
        if not patient_ids:
            return patient_ids
        
        # 转换为字典格式
        if not isinstance(patient_ids, dict):
            # 如果是列表，根据数据库类型选择合适的ID列名
            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
            
            _debug(f'  patient_ids类型: {type(patient_ids)}')
            _debug(f'  db_name: {db_name}')
            
            if db_name in ['eicu', 'eicu_demo']:
                # eICU使用patientunitstayid
                patient_ids = {'patientunitstayid': list(patient_ids)}
                _debug(f'  转换为: {patient_ids}')
            elif db_name in ['aumc']:
                # AUMC使用admissionid
                patient_ids = {'admissionid': list(patient_ids)}
                _debug(f'  转换为: {patient_ids}')
            elif db_name in ['hirid']:
                # HiRID使用patientid
                patient_ids = {'patientid': list(patient_ids)}
                _debug(f'  转换为: {patient_ids}')
            elif db_name in ['mimic', 'mimic_demo']:
                # 🔧 FIX 2026-02-08: MIMIC-III 使用 icustay_id（不是 stay_id）
                patient_ids = {'icustay_id': list(patient_ids)}
                _debug(f'  转换为: {patient_ids}')
            else:
                # MIMIC-IV等使用stay_id
                patient_ids = {'stay_id': list(patient_ids)}
                _debug(f'  转换为: {patient_ids}')
        else:
            patient_ids = dict(patient_ids)  # 复制，避免修改原始数据
        
        # 如果调用方已经提供目标 ID，即使是显式空集也要保留。
        # 空集表示“不选任何患者”，不能继续映射或被解释为全体。
        if target_id_var in patient_ids:
            return patient_ids
        
        # 需要进行 ID 转换
        # 支持的转换：stay_id <-> subject_id 或 icustay_id <-> subject_id
        db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
        
        # 🔧 FIX 2026-02-08: MIMIC-III 使用 icustay_id
        stay_id_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
        
        if target_id_var == 'subject_id' and stay_id_col in patient_ids:
            # 需要从 stay_id/icustay_id 获取 subject_id
            source_var = stay_id_col
            source_values = patient_ids[stay_id_col]
        elif target_id_var == stay_id_col and 'subject_id' in patient_ids:
            # 需要从 subject_id 获取 stay_id/icustay_id
            source_var = 'subject_id'
            source_values = patient_ids['subject_id']
        else:
            raise ConceptExtractionUnavailable(
                concept_id=target_id_var,
                database=db_name or "unknown",
                stage="patient_id_mapping",
                detail=(
                    "Cannot map patient selector "
                    f"{sorted(patient_ids)} to required ID column {target_id_var!r}"
                ),
            )
        
        if not source_values:
            patient_ids[target_id_var] = []
            return patient_ids
        
        # 加载或使用缓存的 ID 映射表。该表是按请求队列过滤的，
        # 因此不能把“已有缓存”当成“已覆盖所有后续 ID”。流式提取
        # 会用同一 loader 依次处理互不重叠的队列；首批 5,000 stay 的
        # partial cache 曾使第二批 stay_id -> subject_id 转换得到空值，
        # 随后 hospital-table 路径因没有患者过滤而读入近似全库。
        mapping_columns = [stay_id_col, 'subject_id']
        mapping_df = self._id_mapping_cache
        if (
            mapping_df is None
            or source_var not in mapping_df.columns
            or target_id_var not in mapping_df.columns
        ):
            missing_source_values = list(dict.fromkeys(source_values))
            mapping_df = None
        else:
            cached_source_values = set(mapping_df[source_var].dropna().tolist())
            missing_source_values = [
                value for value in dict.fromkeys(source_values)
                if value not in cached_source_values
            ]

        if missing_source_values:
            try:
                # eICU doesn't use icustays table
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                if db_name in ['eicu', 'eicu_demo']:
                    # eICU does not use the MIMIC icustays mapping table.
                    return patient_ids
                
                from ..datasource import FilterSpec, FilterOp
                # 🔧 FIX 2026-02-08: MIMIC-III 使用 icustay_id
                stay_id_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
                
                # 加载 icustays 表（只需要 stay_id/icustay_id 和 subject_id）
                filters = [
                    FilterSpec(
                        column=source_var,
                        op=FilterOp.IN,
                        value=missing_source_values,
                    )
                ]
                icustays_table = data_source.load_table(
                    'icustays', 
                    columns=[stay_id_col, 'subject_id'],
                    filters=filters,
                    verbose=False
                )
                if hasattr(icustays_table, 'data'):
                    loaded_mapping = icustays_table.data[mapping_columns].drop_duplicates()
                else:
                    loaded_mapping = icustays_table[mapping_columns].drop_duplicates()

                if mapping_df is None or mapping_df.empty:
                    mapping_df = loaded_mapping
                elif not loaded_mapping.empty:
                    mapping_df = pd.concat(
                        [mapping_df, loaded_mapping],
                        ignore_index=True,
                        copy=False,
                    ).drop_duplicates(subset=mapping_columns, keep='last')
                self._id_mapping_cache = mapping_df
                    
                if verbose:
                    if DEBUG_MODE: print(f"   🔗 加载 ID 映射表: {len(self._id_mapping_cache)} 条记录")
            except TYPED_VALUE_FAILURES:
                raise  # a typed failure keeps its type (D10D)
            except Exception as e:
                if verbose:
                    print(f"   ⚠️  无法加载 icustays 进行 ID 转换: {e}")
                raise ConceptExtractionUnavailable(
                    concept_id=target_id_var,
                    database=db_name or "unknown",
                    stage="patient_id_mapping",
                    detail=f"Cannot map {source_var!r} to {target_id_var!r}: {e}",
                    cause=e,
                ) from e
        
        # 从映射表中获取目标ID
        mapping_df = self._id_mapping_cache
        if mapping_df is None:
            mapping_df = pd.DataFrame(columns=mapping_columns)
            self._id_mapping_cache = mapping_df
        mask = mapping_df[source_var].isin(source_values)
        target_values = mapping_df.loc[mask, target_id_var].unique().tolist()

        # Always materialize the target key, including the legitimate empty
        # mapping.  Callers can then emit an explicit empty IN filter instead
        # of silently omitting the filter and widening to the whole table.
        patient_ids[target_id_var] = target_values
        if target_values:
            if verbose:
                if DEBUG_MODE: print(f"   🔗 ID 转换: {source_var}={len(source_values)}个 → {target_id_var}={len(target_values)}个")
        
        return patient_ids

    @_in_binding_unit
    def load_concepts(
        self,
        concept_names: Iterable[str],
        data_source: ICUDataSource,
        *,
        merge: bool = True,
        aggregate: Optional[Union[str, bool, Mapping[str, object]]] = None,
        patient_ids: Optional[Iterable[object]] = None,
        verbose: bool = True,
        interval: Optional[pd.Timedelta] = None,  # Default 1 hour interval
        align_to_admission: bool = True,  # Align time to ICU admission as anchor
        r_compatible: bool = True,  # 默认启用ricu.R兼容格式
        concept_workers: int = -1,  # 🔧 -1 表示自动检测
        _batch_loading: bool = False,  # 🔧 批量加载模式标志，减少诊断输出
        _skip_concept_cache: bool = False,  # 🔧 跳过概念缓存，用于回调内部加载
        availability_sink: Optional[MutableMapping[str, ConceptAvailabilityRecord]] = None,
        _typed_absence_sink: Optional[TypedAbsenceSink] = None,
        **kwargs,  # Additional parameters for callbacks (e.g., win_length, worst_val_fun)
    ):
        if "vent_definition" in kwargs:
            if kwargs["vent_definition"] == "procedure_v1":
                del kwargs["vent_definition"]
            else:
                validate_chart_vent_definition(data_source, kwargs["vent_definition"])

        names = [name for name in concept_names]
        defer_empty_columns_to_arrow = bool(
            kwargs.pop("_defer_empty_columns_to_arrow", False)
        )
        raw_cache_scope = self._raw_cache_scope(kwargs)
        required_names = self._expand_dependencies(names)  # Ensure dependencies are expanded
        tables: Dict[str, ICUTable] = {}
        aggregators = self._normalise_aggregators(aggregate, required_names)
        config = data_source.config
        db_name = config.name if hasattr(config, 'name') else 'unknown'
        if isinstance(data_source, ICUDataSource):
            from ..storage_layout import validate_concept_layouts
            # The CareVue-only owners validate layouts after admitting the view
            # and its resolved table targets.
            preflight_names = names
            if db_name in {"mimic", "mimic_demo"}:
                preflight_names = [
                    name for name in names
                    if name != "fio2_set" and name not in _C565_RENAL_HISTORY_FIELDS
                ]
            validate_concept_layouts(data_source, self.dictionary, preflight_names)
        # Callbacks need to distinguish an observed empty component from an
        # absent source even when the caller did not request an audit sink.
        availability_context = (
            _AvailabilityLoadContext(str(db_name))
            if availability_sink is not None or any(
                name in {"abx", "samp", "infection_icd"} for name in names
            )
            else None
        )
        
        # Body depth can reach zero while joined workers have yet to enter.
        # Only the wrapper's owner role initializes the record's batch scope.
        record = _TOP_CALL.get()
        is_top_level = record is not None and record.resolver is self
        if is_top_level:
            # A recursive parent can calculate a component that is also an
            # explicitly requested output (SOFA-2 is the production example).
            # Keep only those requested results, by reference, for this call.
            # Deep implementation-only dependencies remain governed by the
            # normal byte-bounded caches.
            self._thread_local.requested_names = frozenset(names)
            self._thread_local.requested_results = {}
            # The batch's stays scope every stay-origin table read of this
            # call (``_stay_table``): one read per table per batch.
            self._batch_stays = _batch_stay_scope(patient_ids)
        
        # 🚀 性能优化: 不要清空 _concept_cache，保留用于递归调用的缓存
        # 只在顶层调用时初始化（检查是否已存在）
        if not hasattr(self, '_concept_cache') or self._concept_cache is None:
            self._concept_cache = {}
        # 初始化当前线程的inflight集合
        self._get_inflight().clear()

        # 存储患者ID用于ricu格式转换
        self._last_patient_ids = list(patient_ids) if patient_ids else None
        
        # 🔧 关键修复：在merge模式下，设置标志以保留NaN行，匹配ricu的完整时间网格风格
        if merge and len(names) > 1:
            kwargs = dict(kwargs)  # 复制kwargs避免修改原始字典
            kwargs['_keep_na_rows'] = True
            # 设置批量加载标志以减少诊断输出
            if len(names) > 3:  # 只在加载多个概念时启用
                _batch_loading = True
                kwargs['_batch_loading'] = True

        if merge and len(names) > 1 and any(
            aggregators[name] is False for name in names
        ):
            raise ValueError(
                "Aggregation must be enabled for all concepts when merge=True."
            )

        # 🔧 CRITICAL FIX: Match R ricu's default interval behavior
        # R ricu uses interval=hours(1L) by default when aggregation is enabled
        # If user specifies aggregate but not interval, default to 1 hour
        if interval is None and aggregate is not None and aggregate is not False:
            # Check if any aggregator is not False
            has_aggregation = any(agg is not False for agg in aggregators.values())
            if has_aggregation:
                interval = pd.Timedelta(hours=1)
        
        total = len(names)

        for name in names:
            if name not in self.dictionary:
                raise KeyError(f"Concept '{name}' not present in dictionary")
            if availability_context is not None:
                availability_context.set_sources(
                    name,
                    self.dictionary[name].for_data_source(config),
                )

        # 🚀 智能并行策略：根据系统资源自动配置并行度
        # -1 表示自动检测，0 表示禁用并行，>0 表示指定的并行数
        if concept_workers == -1:
            # 自动检测系统资源
            try:
                from ..runtime.parallel_config import get_global_config
                parallel_config = get_global_config()
                # 对于多概念加载，使用自动检测的并行数
                if total > 1:
                    concept_workers = parallel_config.max_workers
                    if verbose and not _batch_loading:
                        logger.info(
                            f"🔧 Automatic parallel configuration: {parallel_config.performance_tier} "
                            f"(memory: {parallel_config.total_memory_gb:.1f}GB, "
                            f"workers: {concept_workers})"
                        )
                else:
                    concept_workers = 1
            except Exception:
                concept_workers = 1  # 回退到单线程
        
        effective_workers = concept_workers
        
        # 分析每个概念使用的主表和value_var
        table_to_concepts = {}  # {table_name: [(concept_name, value_var), ...]}
        # 🔧 FIX: 跟踪有多个数据源的概念，这些概念不应使用宽表批量加载
        multi_source_concepts = set()
        src_name = data_source.config.name if hasattr(data_source, 'config') else 'miiv'
        for name in names:
            concept = self.dictionary.get(name)
            if concept and hasattr(concept, 'sources') and concept.sources:
                src_list = concept.sources.get(src_name, [])
                if src_list:
                    # 🔧 FIX: 检查是否有多个数据源（如eICU的map有vitalperiodic和vitalaperiodic）
                    if isinstance(src_list, list) and len(src_list) > 1:
                        multi_source_concepts.add(name)
                    # 获取第一个source的表名和value_var
                    first_src = src_list[0] if isinstance(src_list, list) else src_list
                    table_name = getattr(first_src, 'table', None)
                    value_var = getattr(first_src, 'value_var', None)
                    if table_name:
                        if table_name not in table_to_concepts:
                            table_to_concepts[table_name] = []
                        table_to_concepts[table_name].append((name, value_var))
        
        # 🚀 批量加载优化：检测是否可以使用DuckDB批量加载
        # 宽表如vitalperiodic有多个值列，可以一次性加载并聚合
        WIDE_TABLES = {'vitalperiodic', 'vitalaperiodic', 'dtnursingchart'}
        wide_table_batch_results = {}  # {concept_name: DataFrame}
        wide_table_merged_df = None  # 🚀 保存批量加载的合并结果，避免重复合并
        wide_table_covered_names = set()
        wide_table_frames: List[pd.DataFrame] = []
        materialize_wide_concept_frames = (
            not merge or availability_sink is not None
        )
        
        # 🔧 FIX: 只有当没有多数据源概念时才使用批量加载
        # 因为批量加载只处理一个表，不支持多表合并（如eICU的map需要合并vitalperiodic和vitalaperiodic）
        # 🚀 长表多概念批量加载支持的表（有 _bucket 目录和 sub_var 过滤）
        _MULTI_BATCH_TABLES = {
            'chartevents',       # MIIV/MIMIC
            'data_float_h',      # SIC vitals
            'laboratory',        # SIC labs
            'labevents',         # MIIV/MIMIC labs
            'lab',               # eICU labs
            # 🔧 2026-05-11: HiRID/AUMC 长表加入批量。实测漏掉这两个让 HiRID
            # vitals 7 概念发出 7 次独立 DuckDB 查询，每次扫 81 个 buckets ≈
            # 约570 次 IO，sofa1_full @ 3000 患者要 244s。批量后预计 < 30s。
            'observations',      # HiRID 主长表 (variableid + value)
            'numericitems',      # AUMC 主长表 (itemid + value)
        }
        for shared_table, concepts_info in table_to_concepts.items():
            table_batch_results = {}
            table_batch_df = None
            table_covered_names = set()

            def _detect_batch_id_col(frame: pd.DataFrame, fallback: str) -> str:
                for cand in [fallback, 'stay_id', 'icustay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID', 'subject_id']:
                    if cand in frame.columns:
                        return cand
                return frame.columns[0]

            # 检查是否为宽表且所有概念都有value_var
            # 🚀 优化：对于单个概念也使用批量加载，因为DuckDB聚合比pandas快10倍
            # 🔧 FIX: 排除使用非默认聚合的概念（如sofa_cardio的MAP需要min而非median）
            # 这些概念需要精确控制聚合函数，必须走正常加载路径
            def _wide_batch_callback_safe(name: str) -> bool:
                """Keep raw string/categorical callbacks out of numeric batching."""

                definition = self.dictionary.get(name)
                if definition is None:
                    return True
                for candidate in definition.for_data_source(data_source.config):
                    if candidate.table != shared_table or not candidate.callback:
                        continue
                    callback = candidate.callback.strip()
                    if callback in {
                        "community_vent_mode_control",
                        "community_vent_mode_seq",
                        "community_jinhua_mech_vent",
                        "transform_fun(extract_leading_number)",
                        "transform_fun(set_val(TRUE))",
                    }:
                        return False
                return True

            concepts_info_filtered = [
                (name, val_var) for name, val_var in concepts_info
                if aggregators.get(name) in (None, 'auto', 'median')
                and name not in multi_source_concepts
                and _wide_batch_callback_safe(name)
            ]
            # ⚡ PERF: 跳过已在 _raw_concept_cache 中的概念，避免重复读取宽表
            if self._keep_cache_between_calls and concepts_info_filtered:
                _pid_hash = _compute_patient_ids_hash(patient_ids)
                concepts_info_filtered = [
                    (name, val_var) for name, val_var in concepts_info_filtered
                    # Skip only when the entry will be reused on this grid.
                    if not self._raw_cache_entry_serves(
                        interval, name, _pid_hash,
                        aggregator=aggregators.get(name, "auto"),
                        allow_aggregated=True,
                        cache_scope=raw_cache_scope,
                    )[1]
                ]
            if (
                shared_table in WIDE_TABLES
                and len(concepts_info_filtered) >= 1
                and duckdb_aggregation_enabled()
                # An absent table is the per-concept path's to report.
                and bool(data_source.resolve_target_files(shared_table, consume=False))
            ):
                all_have_value_var = all(val_var is not None for _, val_var in concepts_info_filtered)
                
                if all_have_value_var:
                    try:
                        from ..datasource import load_wide_table_aggregated
                        
                        # 获取所有需要的value_var列（去重，避免DuckDB重复加载同一列）
                        value_columns = list(dict.fromkeys(val_var for _, val_var in concepts_info_filtered))
                        
                        # 计算interval_hours
                        interval_hours = 1.0
                        if interval is not None:
                            if hasattr(interval, 'total_seconds'):
                                interval_hours = interval.total_seconds() / 3600.0
                            elif isinstance(interval, (int, float)):
                                interval_hours = float(interval)
                        
                        # 🔧 获取patient_ids列表 (关键: 处理dict和list两种格式)
                        # patient_ids 可能是 dict 格式 {'patientunitstayid': [1,2,3]} 或 list 格式 [1,2,3]
                        if patient_ids is None:
                            patient_ids_list = None
                        elif isinstance(patient_ids, dict):
                            # dict格式：取第一个values
                            patient_ids_list = list(next(iter(patient_ids.values())))
                        else:
                            patient_ids_list = list(patient_ids)
                        
                        # 🔧 构建 per-column filter bounds（与 R ricu 的 pre-aggregation filter_bounds 一致）
                        column_bounds = {}
                        for concept_name, val_var in concepts_info_filtered:
                            concept = self.dictionary.get(concept_name)
                            if concept:
                                vmin = concept.minimum
                                vmax = concept.maximum
                                if vmin is not None or vmax is not None:
                                    column_bounds[val_var] = (vmin, vmax)
                        
                        if verbose:
                            logger.info(f"🚀 Wide-table batch load: {shared_table} ({len(value_columns)} columns)")
                        
                        # 一次性加载所有列 (使用median与R ricu保持一致)
                        batch_df = load_wide_table_aggregated(
                            data_source,
                            shared_table,
                            value_columns,
                            interval_hours=interval_hours,
                            patient_ids=patient_ids_list,
                            agg_func='median',
                            column_bounds=column_bounds,
                            column_concepts={
                                column: [name for name, val_var in concepts_info_filtered if val_var == column]
                                for column in column_bounds
                            },
                            icu_window=(
                                self._icu_episode_window(
                                    data_source,
                                    pre_admission_hours=self._pre_admission_hours_from_kwargs(kwargs),
                                )
                                if align_to_admission else None
                            ),
                        )
                        note_duckdb_route("wide_table_batch")
                        
                        # 确定ID列和时间列
                        table_cfg = data_source.config.get_table(shared_table)
                        id_col = table_cfg.defaults.id_var
                        if not id_col:
                            icustay_cfg = data_source.config.id_configs.get('icustay')
                            id_col = icustay_cfg.id if icustay_cfg else 'patientunitstayid'
                        id_col = _detect_batch_id_col(batch_df, id_col)
                        
                        # 🚀 处理多概念共享同一 val_var 的情况（如 spo2 和 o2sat 都用 sao2）
                        # 不能用简单 rename — dict 键冲突会导致 last-write-wins
                        # 策略：对共享 val_var 的概念，复制列
                        _val_to_concepts = {}
                        for concept_name, val_var in concepts_info_filtered:
                            _val_to_concepts.setdefault(val_var, []).append(concept_name)
                        
                        for val_var, concept_names in _val_to_concepts.items():
                            if val_var in batch_df.columns:
                                for cname in concept_names:
                                    if cname != val_var:
                                        batch_df[cname] = batch_df[val_var]
                        # 删除不再需要的原始 val_var 列（避免列名混乱）
                        _orig_val_vars = set(_val_to_concepts.keys())
                        _concept_names = {cn for cns in _val_to_concepts.values() for cn in cns}
                        for vv in _orig_val_vars:
                            if vv not in _concept_names and vv in batch_df.columns:
                                batch_df = batch_df.drop(columns=[vv])
                        
                        # A batch hour with no value for any requested concept
                        # is not a row on the per-concept path (MEDIAN over an
                        # all-NULL column still makes a group).
                        _present = [c for c in _concept_names if c in batch_df.columns]
                        if _present:
                            batch_df = batch_df.dropna(subset=_present, how="all").reset_index(drop=True)
                        # 🚀 保存合并后的DataFrame
                        table_batch_df = batch_df
                        table_covered_names = _concept_names
                        
                        # In merge mode ``batch_df`` is already the requested
                        # wide result.  Do not immediately split it back into
                        # one sparse DataFrame per concept: those copies were
                        # retained alongside the wide frame and often doubled
                        # peak memory.  Dict-mode and availability audits still
                        # materialize their per-concept public objects.
                        if materialize_wide_concept_frames:
                            for concept_name, val_var in concepts_info_filtered:
                                concept_df = batch_df.loc[
                                    batch_df[concept_name].notna(),
                                    [id_col, 'charttime', concept_name],
                                ]
                                _tbl = ICUTable(
                                    data=concept_df,
                                    id_columns=[id_col],
                                    index_column='charttime',
                                    value_column=concept_name
                                )
                                _tbl._pre_aggregated = True
                                table_batch_results[concept_name] = _tbl
                        
                        if verbose:
                            logger.info(f"✅ Wide-table batch load finished; loaded {len(concepts_info_filtered)} concepts")
                        
                    except (
                        DuckDBQueryInterrupted, StorageIntegrityError, UndeclaredUnitError,
                        SourceBoundsAuditError,
                    ):
                        raise
                    except ConceptError:
                        raise
                    except TYPED_VALUE_FAILURES:
                        raise  # a typed failure keeps its type (D10D)
                    except Exception as e:
                        # The per-concept path is not a fallback for a failed
                        # batch read; a failure here has no value to publish.
                        from .errors import ConceptTableReadError

                        raise ConceptTableReadError(
                            database=getattr(data_source.config, "name", ""),
                            table=shared_table,
                            stage="wide_table_batch_aggregation",
                            detail=f"{type(e).__name__}: {e}",
                            cause=e,
                        ) from e

            # 🚀 长表多概念批量加载：同一 itemid/sub_var 表的一次扫描多列聚合
            elif (
                shared_table in _MULTI_BATCH_TABLES
                and len(concepts_info) >= 2
                and duckdb_aggregation_enabled()
                and bool(data_source.resolve_target_files(shared_table, consume=False))
                # Route only databases the batch loader implements; a failed
                # batch read is a failure, not a cue to re-read per concept.
                and str(getattr(data_source.config, "name", "")).replace("_demo", "")
                in {"miiv", "mimic", "nwicu", "hirid", "aumc", "sic", "eicu"}
                # SICdb minute rows come from rawdata, read per concept.
                and not sicdb_minute_rows_apply(
                    getattr(data_source.config, "name", ""), shared_table, kwargs, interval,
                )
            ):
                try:
                    from ..datasource import load_bucketed_table_multi_aggregated

                    # 🔧 FIX 2026-05: 排除使用非默认聚合的概念（如 safi/pafi 的 fio2 需要 max，o2sat/po2 需要 min）
                    # 这些概念必须走单概念加载路径，以便正确传递 agg_func 给 DuckDB。
                    # 否则批量路径会强制使用 MEDIAN，导致 pafi/safi 与 ricu 不一致。
                    _concepts_for_batch = [
                        (name, val_var) for name, val_var in concepts_info
                        if aggregators.get(name) in (None, 'auto', 'median')
                        and name not in multi_source_concepts
                    ]

                    # ⚡ PERF: 跳过已在缓存中的概念，避免重复读取长表
                    if self._keep_cache_between_calls:
                        _pid_hash = _compute_patient_ids_hash(patient_ids)
                        _concepts_for_batch = [
                            (name, val_var) for name, val_var in _concepts_for_batch
                            if not self._raw_cache_entry_serves(
                                interval, name, _pid_hash,
                                aggregator=aggregators.get(name, "auto"),
                                allow_aggregated=True,
                                cache_scope=raw_cache_scope,
                            )[1]
                        ]

                    batch_itemids = {}
                    batch_bounds = {}
                    batch_sub_var = None
                    for concept_name, _ in _concepts_for_batch:
                        if concept_name == "urine":
                            # The single-concept SQL owner also preserves source-clock receipts.
                            continue
                        if concept_name in multi_source_concepts:
                            continue
                        concept = self.dictionary.get(concept_name)
                        if not concept or not getattr(concept, 'sources', None):
                            continue
                        src_list = concept.sources.get(src_name, [])
                        if not src_list or len(src_list) != 1:
                            continue
                        src = src_list[0]
                        if getattr(src, 'callback', None):
                            continue
                        # Declared row filters need the row columns the batch
                        # aggregate does not keep; the concept takes the
                        # single-concept path, which applies them (eICU
                        # differentials reported outside % were pooled into
                        # basos/eos/lymph/...; 2026-11-04 audit round 4, R4-039).
                        _params = getattr(src, 'params', None) or {}
                        if any(
                            _params.get(_key)
                            for _key in ("excluded_statuses", "exclude_regex", "require_regex", "require_empty_var", "deduplicate_by", "source_item_columns", "specimen_status")
                        ):
                            continue
                        _sub_var = getattr(src, 'sub_var', None)
                        if not _sub_var:
                            continue
                        ids = getattr(src, 'ids', None)
                        if ids is None:
                            continue
                        # Track sub_var (must be consistent within a table)
                        if batch_sub_var is None:
                            batch_sub_var = _sub_var
                        elif _sub_var != batch_sub_var:
                            continue
                        ids_list = ids if isinstance(ids, list) else [ids]
                        # Handle string IDs (eICU labname) vs int IDs
                        if isinstance(ids_list[0], str):
                            batch_itemids[concept_name] = [str(x) for x in ids_list]
                        else:
                            batch_itemids[concept_name] = [int(x) for x in ids_list]
                        batch_bounds[concept_name] = {
                            "min": _get_concept_bounds(concept_name, "min"),
                            "max": _get_concept_bounds(concept_name, "max"),
                        }

                    if len(batch_itemids) >= 2:
                        interval_hours = 1.0
                        if interval is not None:
                            if hasattr(interval, 'total_seconds'):
                                interval_hours = interval.total_seconds() / 3600.0
                            elif isinstance(interval, (int, float)):
                                interval_hours = float(interval)

                        if patient_ids is None:
                            patient_ids_list = None
                        elif isinstance(patient_ids, dict):
                            patient_ids_list = list(next(iter(patient_ids.values())))
                        else:
                            patient_ids_list = list(patient_ids)

                        # Determine value_column from table config
                        table_cfg = data_source.config.get_table(shared_table)
                        _val_col = getattr(table_cfg.defaults, 'val_var', None) or 'valuenum'
                        _time_col = getattr(table_cfg.defaults, 'index_var', None)

                        batch_df = load_bucketed_table_multi_aggregated(
                            data_source,
                            shared_table,
                            batch_itemids,
                            value_column=_val_col,
                            interval_minutes=interval_hours * 60.0,
                            patient_ids=patient_ids_list,
                            agg_func='median',
                            itemid_col=batch_sub_var,
                            concept_bounds=batch_bounds,
                            time_col=_time_col,
                            icu_window=(
                                self._icu_episode_window(
                                    data_source,
                                    pre_admission_hours=self._pre_admission_hours_from_kwargs(kwargs),
                                )
                                if align_to_admission else None
                            ),
                        )
                        note_duckdb_route("long_table_batch")

                        id_col = _detect_batch_id_col(batch_df, 'stay_id')

                        # Detect the time column in batch output
                        # AUMC outputs measuredat_minutes, others output charttime
                        _time_col_out = 'charttime'
                        if 'measuredat_minutes' in batch_df.columns:
                            _time_col_out = 'measuredat_minutes'

                        # AUMC batch-multi output is still on the database-wide
                        # absolute minute clock.  Route it through the same ICU
                        # admission alignment as the single-concept path; a
                        # bare minutes->hours conversion leaves repeat
                        # admissions shifted by tens of thousands of hours.
                        _db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                        if _db_name == 'aumc' and _time_col_out == 'measuredat_minutes' and not batch_df.empty:
                            batch_df = batch_df.copy()
                            batch_df = self._align_time_to_admission(
                                batch_df,
                                data_source,
                                [id_col],
                                _time_col_out,
                                pre_admission_hours=(
                                    self._pre_admission_hours_from_kwargs(kwargs)
                                ),
                            )
                            # The all-covered fast path returns this frame
                            # directly, bypassing the regular R-format merger
                            # that normally canonicalises the time-column name.
                            # Streamed derived vitals therefore need the
                            # producer to publish the canonical key here.
                            batch_df = batch_df.rename(
                                columns={_time_col_out: "charttime"}
                            )
                            _time_col_out = "charttime"
                        elif (
                            _db_name.startswith(("mimic", "miiv"))
                            and _time_col_out in batch_df.columns
                            and not batch_df.empty
                        ):
                            # Audit round 2 (R2-05): the batch output is on
                            # ICU-relative hours, but it skipped the episode
                            # window every single-concept load applies.
                            # MIMIC labevents are stay-mapped by admission,
                            # so module loads kept labs from -2,487 h to far
                            # past discharge and fed them to the creatinine
                            # baseline and KDIGO.  For MIMIC, numeric hours
                            # are only quarantined, never rescaled.
                            batch_df = self._align_time_to_admission(
                                batch_df,
                                data_source,
                                [id_col],
                                _time_col_out,
                                pre_admission_hours=(
                                    self._pre_admission_hours_from_kwargs(kwargs)
                                ),
                            )

                        covered_names = set()
                        for concept_name in batch_itemids:
                            if concept_name not in batch_df.columns:
                                continue
                            if materialize_wide_concept_frames:
                                concept_df = batch_df.loc[
                                    batch_df[concept_name].notna(),
                                    [id_col, _time_col_out, concept_name],
                                ]
                                _tbl = ICUTable(
                                    data=concept_df,
                                    id_columns=[id_col],
                                    index_column=_time_col_out,
                                    value_column=concept_name,
                                )
                                _tbl._pre_aggregated = True
                                table_batch_results[concept_name] = _tbl
                            covered_names.add(concept_name)

                        if covered_names:
                            keep_cols = [id_col, _time_col_out] + [name for name in names if name in covered_names and name in batch_df.columns]
                            table_batch_df = (
                                batch_df
                                if list(batch_df.columns) == keep_cols
                                else batch_df.loc[:, keep_cols]
                            )
                            # Hours whose only rows were bounded away have no value.
                            table_batch_df = table_batch_df.dropna(
                                subset=keep_cols[2:], how="all"
                            ).reset_index(drop=True)
                            table_covered_names = set(covered_names)

                        if verbose and covered_names:
                            logger.info(
                                "✅ Long-table batch load finished: %s (%d/%d concepts)",
                                shared_table,
                                len(covered_names),
                                len(names),
                            )
                except (
                    DuckDBQueryInterrupted, StorageIntegrityError,
                    UndeclaredUnitError, SourceBoundsAuditError,
                ):
                    # A declared-unit refusal (e.g. an invalid FiO2 unit)
                    # keeps its type and reason, as on the single-concept owner.
                    raise
                except ConceptError:
                    raise
                except TYPED_VALUE_FAILURES:
                    raise  # a typed failure keeps its type (D10D)
                except Exception as e:
                    # Same contract as the wide batch: no silent per-concept
                    # re-read after a failed batch read.
                    from .errors import ConceptTableReadError

                    raise ConceptTableReadError(
                        database=getattr(data_source.config, "name", ""),
                        table=shared_table,
                        stage="long_table_batch_aggregation",
                        detail=f"{type(e).__name__}: {e}",
                        cause=e,
                    ) from e

            if table_batch_results:
                wide_table_batch_results.update(table_batch_results)
            if table_batch_df is not None and not table_batch_df.empty:
                wide_table_frames.append(table_batch_df)
                wide_table_covered_names.update(table_covered_names)

        if wide_table_frames:
            wide_table_merged_df = wide_table_frames[0]
            for frame in wide_table_frames[1:]:
                # Find common time column (charttime or measuredat_minutes)
                _time_merge = 'charttime'
                for candidate in ('charttime', 'measuredat_minutes'):
                    if candidate in wide_table_merged_df.columns and candidate in frame.columns:
                        _time_merge = candidate
                        break
                merge_keys = [wide_table_merged_df.columns[0], _time_merge]
                wide_table_merged_df = wide_table_merged_df.merge(frame, on=merge_keys, how='outer', sort=False)

        # 如果没有使用批量加载，使用串行加载
        if not wide_table_covered_names and len(table_to_concepts) == 1 and concept_workers > 1 and total > 1:
            shared_table = list(table_to_concepts.keys())[0]
            if verbose:
                logger.info(f"🔄 All {total} concepts share table '{shared_table}'; loading serially to share the cache")
            effective_workers = 1
        
        # 🚀 新优化：检测共享子概念，强制串行加载以利用缓存
        # 例如 uo_6h, uo_12h, uo_24h 都有子概念 urine, weight
        # 如果并行加载，每个线程都会各自加载 urine/weight，浪费时间
        if effective_workers > 1 and total > 1:
            # 收集所有概念的子概念（递归展开）
            all_sub_concepts = {}  # {sub_concept: [parent_concepts]}
            
            def collect_sub_concepts(concept_name: str, visited: set) -> set:
                """递归收集概念的所有子概念"""
                if concept_name in visited:
                    return set()
                visited.add(concept_name)
                result = set()
                concept = self.dictionary.get(concept_name)
                if concept and concept.sub_concepts:
                    for sub in concept.sub_concepts:
                        result.add(sub)
                        # 递归收集子概念的子概念
                        result.update(collect_sub_concepts(sub, visited))
                return result
            
            for name in names:
                visited = set()  # 🔧 FIX: 空集，让函数自己添加避免循环
                subs = collect_sub_concepts(name, visited)
                for sub in subs:
                    if sub not in all_sub_concepts:
                        all_sub_concepts[sub] = []
                    all_sub_concepts[sub].append(name)
            
            # 检查是否有共享的子概念（被多个概念引用）
            shared_sub_concepts = [sub for sub, parents in all_sub_concepts.items() if len(parents) > 1]
            requested_dependency_overlap = _requested_dependency_overlap(
                self.dictionary,
                names,
            )
            if shared_sub_concepts or requested_dependency_overlap:
                if verbose:
                    hazards = sorted(
                        set(shared_sub_concepts) | set(requested_dependency_overlap)
                    )
                    logger.info(
                        "🔄 Detected overlapping-dependency concepts %s; loading serially to reuse the cache",
                        hazards,
                    )
                effective_workers = 1

        sofa_reference = {}
        pins = kwargs.get("_definition_version_pins")
        if pins:
            from ..scores.sofa_mimic import PIN, SOFA_ROOTS, load_sofa_reference

            by_name = dict(pins)
            pinned = [
                name
                for name in names
                if name in SOFA_ROOTS and by_name.get(name) == f"{name}@{PIN}"
            ]
            if pinned:
                sofa_reference = load_sofa_reference(
                    data_source, pinned, patient_ids, align_to_admission, kwargs.get("keep_components", False)
                )

        def _resolve(
            name: str,
            position: int,
        ) -> tuple[str, Optional[ICUTable]]:
            # 🚀 如果已经通过批量加载获取了数据，直接返回
            if name in sofa_reference:
                return name, sofa_reference[name]

            if name in wide_table_batch_results:
                concept_table = wide_table_batch_results[name]
                if verbose and logger.isEnabledFor(logging.INFO):
                    row_count = len(concept_table.data) if (isinstance(concept_table, ICUTable) or hasattr(concept_table, 'data')) else len(concept_table)
                    logger.info("✅  Concept '%s' (batch) loaded (rows: %s)", name, row_count)
                return name, concept_table
            if name in wide_table_covered_names:
                # merge=True can return the producer-built wide frame directly.
                # A per-concept sparse table would only duplicate that payload.
                return name, None
            
            if verbose and logger.isEnabledFor(logging.INFO):
                logger.info("➡️  [%d/%d] Loading concept '%s'", position, total, name)

            resolve_kwargs = kwargs
            if (
                availability_sink is not None
                and name == "kdigo_aki"
                and kwargs.get("rrt_definition") == "crrt_only"
            ):
                resolve_kwargs = dict(kwargs, availability_sink=availability_sink)
            concept_table = self._ensure_concept_loaded(
                name,
                data_source,
                aggregators,
                patient_ids,
                verbose,
                interval,
                align_to_admission,
                resolve_kwargs,
                _skip_concept_cache=_skip_concept_cache,
                availability_context=availability_context,
            )
            declare_resolved_time_index(
                concept_table, align_to_admission=align_to_admission,
                interval=interval if aggregators[name] is not False else None,
            )
            if verbose and logger.isEnabledFor(logging.INFO):
                if isinstance(concept_table, ICUTable) or hasattr(concept_table, 'data'):
                    row_count = len(concept_table.data)
                elif isinstance(concept_table, pd.DataFrame):
                    row_count = len(concept_table)
                else:
                    row_count = "N/A"
                logger.info("✅  Concept '%s' loaded (rows: %s)", name, row_count)
            return name, concept_table

        depth_entered = False
        try:
            with self._cache_lock:
                self._load_depth += 1
                depth_entered = True
            results: Dict[str, ICUTable] = {}
            if effective_workers > 1 and total > 1:
                with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                    # Each worker runs in a copy of this call's context, so its
                    # reads (and nested loads) verify against this call's unit.
                    future_map = {
                        executor.submit(contextvars.copy_context().run, _resolve, name, idx): name
                        for idx, name in enumerate(names, start=1)
                    }
                    for future in as_completed(future_map):
                        name, concept_table = future.result()
                        if concept_table is not None:
                            results[name] = concept_table
            else:
                for idx, name in enumerate(names, start=1):
                    name, concept_table = _resolve(name, idx)
                    if concept_table is not None:
                        results[name] = concept_table

            tables = {name: results[name] for name in names if name in results}
            value_dtypes = {
                name: table.data[name].dtype
                for name, table in tables.items() if name in table.data.columns
            }

            def _materialize_covered_wide_tables_for_fallback() -> None:
                """Recreate sparse tables only if the direct wide merge cannot finish."""
                if wide_table_merged_df is None or wide_table_merged_df.empty:
                    return
                id_col = wide_table_merged_df.columns[0]
                time_col = next(
                    (
                        candidate
                        for candidate in ("charttime", "measuredat_minutes")
                        if candidate in wide_table_merged_df.columns
                    ),
                    None,
                )
                if time_col is None:
                    return
                for concept_name in wide_table_covered_names:
                    if concept_name in tables or concept_name not in wide_table_merged_df:
                        continue
                    concept_df = wide_table_merged_df.loc[
                        wide_table_merged_df[concept_name].notna(),
                        [id_col, time_col, concept_name],
                    ]
                    concept_table = ICUTable(
                        data=concept_df,
                        id_columns=[id_col],
                        index_column=time_col,
                        value_column=concept_name,
                    )
                    concept_table._pre_aggregated = True
                    tables[concept_name] = concept_table

            if _typed_absence_sink is not None:
                reasons = {}
                for name in names:
                    receipt = table_availability(tables.get(name), name)
                    if receipt is not None and receipt.evaluation_status == "not_evaluable" and receipt.reason_code:
                        reasons[name] = receipt.reason_code
                _typed_absence_sink.observe(names, reasons)

            if availability_sink is not None and availability_context is not None:
                unavailable_by_table: Dict[str, List[str]] = {}
                for name in names:
                    record = _build_availability_record(
                        concept_name=name,
                        definition=self.dictionary[name],
                        database=availability_context.database,
                        table=tables[name],
                        availability_context=availability_context,
                    )
                    availability_sink[name] = record
                    if record.reason == "source_unavailable":
                        for table_name in record.missing_tables:
                            unavailable_by_table.setdefault(table_name, []).append(name)

                for table_name, affected_concepts in sorted(unavailable_by_table.items()):
                    warn_key = (
                        "source_unavailable",
                        str(availability_context.database),
                        str(table_name),
                    )
                    if warn_key in _MISSING_SOURCE_WARNED:
                        continue
                    logger.warning(
                        "source table '%s' not available for %s; concepts [%s] marked source_unavailable",
                        table_name,
                        availability_context.database,
                        ", ".join(sorted(set(affected_concepts))),
                    )
                    _MISSING_SOURCE_WARNED.add(warn_key)
                self._last_availability = dict(availability_sink)

            renal_receipt = next((
                table_availability(table, name) for name, table in tables.items()
                if db_name == "mimic" and name in _C565_RENAL_HISTORY_FIELDS
            ), None)
            if not merge:
                # 如果是r_compatible模式且只有一个概念，返回ricu.R格式的DataFrame
                if r_compatible and len(tables) == 1:
                    concept_name = list(tables.keys())[0]
                    logger.debug("Debug: calling _to_r_format for concept %s", concept_name)
                    # 计算interval_hours
                    interval_hours = 1.0
                    if interval is not None:
                        if hasattr(interval, 'total_seconds'):
                            interval_hours = interval.total_seconds() / 3600.0
                        elif isinstance(interval, (int, float)):
                            interval_hours = float(interval)
                    frame = self._to_r_format(tables[concept_name], concept_name, interval_hours=interval_hours)
                    return add_carevue_history_window(frame, renal_receipt)
                if renal_receipt is not None and renal_receipt.prior_window is not None:
                    for name in _C565_RENAL_HISTORY_FIELDS:
                        if name in tables:
                            table = tables[name].copy()
                            add_carevue_history_window(table.data, renal_receipt)
                            tables[name] = table
                return tables

            # A merged output publishes ett_gcs on the ricu hourly grid, the
            # same cells the GCS callback reads (window_expansion owns it), so
            # a concept loaded alone and a module export carry one column.
            self._publish_inclusive_any_windows(tables, names, interval)

            # 🚀 如果有宽表批量加载的合并结果，直接使用（避免重复合并）
            # A partial numeric batch must still merge callback concepts in
            # every database (rates, windows, specimen-dependent measurements).
            if wide_table_merged_df is not None and not r_compatible and (
                wide_table_covered_names >= set(names)
            ):
                if verbose:
                    logger.info("🚀 Using the merged result of the wide-table batch load; skipping the merge step")
                return self._ensure_requested_concept_columns(
                    wide_table_merged_df,
                    names,
                    materialize_missing=not defer_empty_columns_to_arrow,
                    value_dtypes=value_dtypes,
                    logical_names=self._declared_logical_names(names, data_source),
                )

            # 如果是r_compatible模式，使用增强的ricu风格合并
            if r_compatible:
                # 🔧 FIX 2025-02-13: For single win_tbl target concepts, return original format
                # R ricu returns win_tbl format directly without merging/aggregation
                if len(names) == 1:
                    concept_name = names[0]
                    definition = self.dictionary.get(concept_name)
                    if definition and getattr(definition, 'target', 'ts_tbl') == 'win_tbl':
                        if concept_name in tables:
                            table = tables[concept_name]
                            # Handle different table types: ICUTable, WinTbl, DataFrame
                            df = None
                            if hasattr(table, 'data'):
                                df = table.data.copy()
                            elif isinstance(table, pd.DataFrame):
                                df = table.copy()
                            
                            if df is not None and not df.empty:
                                # Ensure value column is named after concept
                                if concept_name not in df.columns:
                                    for cand in ['value', 'valuenum', 'rate']:
                                        if cand in df.columns:
                                            df = df.rename(columns={cand: concept_name})
                                            break
                                # Determine ID column for this database
                                db_name = data_source.config.name if data_source and hasattr(data_source, 'config') else 'miiv'
                                id_col_map = {
                                    'miiv': 'stay_id', 'eicu': 'patientunitstayid',
                                    'aumc': 'admissionid', 'hirid': 'patientid',
                                    'mimic': 'icustay_id', 'sic': 'CaseID'
                                }
                                target_id_col = id_col_map.get(db_name, 'stay_id')
                                result_cols = []
                                for cand in [target_id_col, 'stay_id', 'patientunitstayid', 'admissionid', 'patientid', 'icustay_id', 'CaseID']:
                                    if cand in df.columns:
                                        result_cols.append(cand)
                                        break
                                # The table's declared index wins: a name list
                                # alone dropped SICdb's ``Offset`` and published
                                # the window concept without a time (r13gcs).
                                time_col = getattr(table, 'index_column', None) or getattr(table, 'index_var', None)
                                if time_col not in df.columns:
                                    time_col = None
                                for cand in ['nursingchartoffset', 'nursingchartentryoffset', 'observationoffset',
                                             'charttime', 'measuredat', 'datetime', 'givenat', 'starttime', 'start']:
                                    if time_col is None and cand in df.columns:
                                        time_col = cand
                                        break
                                if time_col:
                                    result_cols.append(time_col)
                                if 'dur_var' in df.columns:
                                    result_cols.append('dur_var')
                                elif 'dex_dur' in df.columns:
                                    df = df.rename(columns={'dex_dur': 'dur_var'})
                                    result_cols.append('dur_var')
                                if concept_name in df.columns:
                                    result_cols.append(concept_name)
                                df = df[[c for c in result_cols if c in df.columns]]
                                if verbose:
                                    logger.info(f"🔧 win_tbl concept '{concept_name}' returned in its raw format: {len(df)} rows, columns={df.columns.tolist()}")
                                return df
                
                # 🚀 宽表优化：如果有批量加载的合并结果，直接用它
                if wide_table_merged_df is not None:
                    _all_covered = wide_table_covered_names >= set(names)
                    if not _all_covered and wide_table_covered_names:
                        merged_partial = self._merge_partial_wide_result(
                            wide_table_merged_df,
                            tables,
                            names,
                            wide_table_covered_names,
                            data_source=data_source,
                        )
                        if merged_partial is not None:
                            if verbose:
                                logger.info("🚀 Using the partial wide-table batch result and merging only the remaining concepts")
                            frame = self._ensure_requested_concept_columns(
                                merged_partial,
                                names,
                                materialize_missing=not defer_empty_columns_to_arrow,
                                value_dtypes=value_dtypes,
                                logical_names=self._declared_logical_names(names, data_source),
                            )
                            return add_carevue_history_window(frame, renal_receipt)
                        # Partial merge failed (e.g. non-charttime time column) — fall through to full merge
                    elif _all_covered:
                        if verbose:
                            logger.info("🚀 Using the merged result of the wide-table batch load (ricu format)")
                        _sort_time = 'charttime'
                        for _tc in ('charttime', 'measuredat_minutes'):
                            if _tc in wide_table_merged_df.columns:
                                _sort_time = _tc
                                break
                        return self._ensure_requested_concept_columns(
                            wide_table_merged_df.reset_index(drop=True),
                            names,
                            materialize_missing=not defer_empty_columns_to_arrow,
                            value_dtypes=value_dtypes,
                            logical_names=self._declared_logical_names(names, data_source),
                        )
                _materialize_covered_wide_tables_for_fallback()
                frame = self._to_r_format_merged_enhanced(
                    tables,
                    names,
                    interval,
                    data_source=data_source,
                    materialize_missing_concepts=not defer_empty_columns_to_arrow,
                    consume_sources=True,
                )
                return add_carevue_history_window(frame, renal_receipt)

            if wide_table_merged_df is not None:
                _materialize_covered_wide_tables_for_fallback()
                for name in wide_table_covered_names:
                    declare_resolved_time_index(
                        tables[name], align_to_admission=align_to_admission, interval=interval,
                    )
            # Exact interval starts need the window materialiser even when a
            # file layout or a cache hit leaves no numeric batch to merge.
            # Keep a single concept's native event table unchanged.
            if len(names) > 1 and any(
                isinstance(tables.get(name), WinTbl)
                or name in compat.WINDOW_CONCEPTS
                or name in compat.WIN_TBL_CONCEPTS
                or name in compat.DURATION_CONCEPTS
                or name.endswith(("_rate", "_dur"))
                for name in names
            ):
                frame = self._to_r_format_merged_enhanced(
                    tables, names, interval, data_source=data_source,
                    materialize_missing_concepts=not defer_empty_columns_to_arrow,
                    consume_sources=True,
                )
                return add_carevue_history_window(frame, renal_receipt)
            merged = self._ensure_requested_concept_columns(
                self._merge_tables(
                    tables, relative_axis=bool(align_to_admission and interval is not None)
                ),
                names,
                materialize_missing=not defer_empty_columns_to_arrow,
                value_dtypes=value_dtypes,
                logical_names=self._declared_logical_names(names, data_source),
            )
            return add_carevue_history_window(merged, renal_receipt)
        finally:
            with self._cache_lock:
                if depth_entered:
                    self._load_depth -= 1
            # Shared state ends with the record, after all joined users leave.

    def _end_top_level_load(self) -> None:
        """Release a top-level call's caches and request state (every exit path)."""
        self._clear_request_state()
        self._release_call_caches()

    def _clear_request_state(self) -> None:
        """This thread's request state (inflight set, requested results)."""
        self._get_inflight().clear()
        self._thread_local.requested_names = None
        self._thread_local.requested_results = None

    def _release_call_caches(self) -> None:
        """The call's shared caches, then the allocator."""
        with self._cache_lock:
            self._concept_cache.clear()
            # 🔧 _concept_data_cache 始终清除：在全患者规模(200K+)下
            # 保留会导致 ~30GB 内存占用，引发严重的 swap 性能退化
            self._concept_data_cache.clear()
            if not self._keep_cache_between_calls:
                # 🔧 FIX: 顶层调用结束后清除内存缓存，避免碎片内存泄漏
                # 磁盘缓存（_store_in_disk_cache）已负责跨调用复用
                self._clear_raw_concept_cache()
                self._table_cache.clear()
                self._drop_cache_accounting()
            else:
                self._drop_cache_accounting('concept', 'data')

        # Request-owned component references were dropped first
        # (``_clear_request_state``): keeping them past ``release_memory``
        # made that call ineffective for the large SOFA component frames.
        # 🔧 释放碎片内存
        from ..runtime.memory_manager import release_memory
        release_memory()

    def _load_single_concept(
        self,
        concept_name: str,
        data_source: ICUDataSource,
        *,
        aggregator: object,
        patient_ids: Optional[Iterable[object]],
        verbose: bool = True,
        interval: Optional[pd.Timedelta] = None,
        align_to_admission: bool = True,
        availability_context: Optional[_AvailabilityLoadContext] = None,
        **kwargs,  # Additional parameters for callbacks
    ) -> ICUTable:
        if minute_resolution_requested(kwargs, interval) and active_minute_rate_grid() is None:
            # Rate callbacks bin at the opt-in grid inside this load (and its
            # sub-concept loads); owner: concept/minute_resolution.py.
            with minute_rate_grid(kwargs, interval):
                return self._load_single_concept(
                    concept_name, data_source, aggregator=aggregator, patient_ids=patient_ids,
                    verbose=verbose, interval=interval, align_to_admission=align_to_admission,
                    availability_context=availability_context, **kwargs,
                )
        storage: ConceptDataSourceStorage = data_source
        # 🔧 批量加载模式：减少诊断输出
        batch_loading = kwargs.get('_batch_loading', False)
        if batch_loading:
            verbose = False  # 批量加载时抑制verbose输出
        from .sicdb_sources import source_definition

        # BEGIN NEE OPTION
        option = kwargs.get("norepi_equiv_definition")
        if concept_name == "norepi_equiv" and option is not None:
            from .interval_nee import load_interval_nee

            return load_interval_nee(data_source, patient_ids, option)
        # END NEE OPTION
        definition = source_definition(self.dictionary[concept_name], data_source.config.name)
        crrt_only = concept_name == "acute_rrt_input" and kwargs.get("rrt_definition") == "crrt_only"
        if crrt_only:
            mode = self.dictionary["crrt_mode_input"]
            (source,) = mode.sources["miiv"]
            source = replace(
                source, ids=[227290, 224146], value_var="value", callback="crrt_state"
            )
            definition = replace(mode, name=concept_name, sources={"miiv": [source]})

        _icu_window_memo: list = []

        def _duckdb_icu_window():
            """The episode window this concept's pandas clip applies, or None."""
            if not align_to_admission:
                return None
            if not _icu_window_memo:
                _icu_window_memo.append(self._icu_episode_window(
                    data_source,
                    pre_admission_hours=self._pre_admission_hours_from_kwargs(kwargs),
                    keep_post_discharge=concept_name in POST_DISCHARGE_OUTCOME_CONCEPTS,
                ))
            return _icu_window_memo[0]

        # 🔧 FIX 2025-02-14: vent_ind 是特殊的 rec_cncpt - 它有 callback 且需要正确的 win_tbl 格式
        # 其他有 callback 的概念（如 gcs, sofa_*）可能有直接的数据源，应该优先使用直接加载
        if concept_name in {"mech_vent", "vent_ind"} and "vent_definition" in kwargs:
            frame = ventilation_episodes(data_source, vent_definition=kwargs["vent_definition"])
            if patient_ids is not None:
                stay_ids = self._expand_patient_ids(patient_ids, "stay_id", data_source, False)
                frame = frame.loc[frame["stay_id"].isin(stay_ids)]
            levels = {"InvasiveVent": "invasive", "NonInvasiveVent": "noninvasive"}
            frame = frame.loc[frame["ventilation_status"].isin(levels)].copy()
            frame["mech_vent"] = frame.pop("ventilation_status").map(levels)
            frame["dur_var"] = (frame.pop("endtime") - frame["starttime"]).dt.total_seconds() / 3600
            if concept_name == "vent_ind":
                frame = frame.loc[frame.pop("mech_vent").eq("invasive")].assign(vent_ind=True)
            _declare_dur_var_hours(frame)
            if align_to_admission:
                frame = self._align_time_to_admission(
                    frame, data_source, ["stay_id"], "starttime",
                    pre_admission_hours=self._pre_admission_hours_from_kwargs(kwargs),
                )
            return WinTbl(frame, ["stay_id"], "starttime", "dur_var", interval)

        use_recursive = False
        has_direct_source = False  # 标记是否有直接的表 source
        # 只有 vent_ind 必须使用 callback（R ricu 的行为）
        must_use_callback = definition.callback is not None and concept_name == 'vent_ind'
        if definition.sub_concepts and not must_use_callback:
            # 检查当前数据源是否有直接的表定义
            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
            
            if db_name and hasattr(definition, 'sources') and db_name in definition.sources:
                db_sources = definition.sources[db_name]
                if isinstance(db_sources, list):
                    for db_source in db_sources:
                        db_source_dict = db_source.__dict__ if hasattr(db_source, '__dict__') else db_source
                        # 如果 source 有 table 定义（而不仅仅是 concepts），则使用直接加载
                        if 'table' in db_source_dict and db_source_dict.get('table'):
                            has_direct_source = True
                            break
            
            # 只有当没有直接 source 定义时，才使用递归加载
            use_recursive = not has_direct_source
        
        if use_recursive:
            return self._load_recursive_concept(
                concept_name,
                definition,
                data_source,
                aggregator=aggregator,
                patient_ids=patient_ids,
                verbose=verbose,  # 传递verbose参数
                interval=interval,  # Pass interval
                align_to_admission=align_to_admission,  # Pass align flag
                **kwargs,  # Pass kwargs to recursive concept
            )
        
        # Check if this concept has a concept-level callback
        # Skip callback if _bypass_callback flag is set (to avoid infinite recursion)
        # 🔧 FIX: 也跳过 callback 如果这是一个有直接 source 的 rec_cncpt
        # 例如 eICU 的 tgcs - 有 sum_components callback 但应该直接从表加载
        skip_callback = kwargs.get('_bypass_callback', False) or has_direct_source
        if definition.callback and not skip_callback:
            # Try to execute the callback if it's registered
            try:
                # 🔧 FIX 2025-02-14: Load sub-concepts for callbacks that need them
                tables = {}
                if definition.sub_concepts:
                    for sub_name in definition.sub_concepts:
                        try:
                            sub_result = self._load_single_concept(
                                sub_name, 
                                data_source, 
                                aggregator=aggregator,
                                patient_ids=patient_ids,
                                verbose=False,
                                interval=interval,
                                align_to_admission=align_to_admission,
                                availability_context=availability_context,
                                _bypass_callback=True,  # Prevent infinite recursion
                            )
                            if sub_result is not None:
                                tables[sub_name] = sub_result
                        except TYPED_VALUE_FAILURES:
                            raise  # a typed failure keeps its type (D10D)
                        except Exception as e:
                            # A callback run without one of its inputs would
                            # publish a partial or empty concept.
                            raise RuntimeError(
                                f"sub_concept_load_failed: {sub_name} for {concept_name} "
                                f"({type(e).__name__}: {e})"
                            ) from e
                
                callback_context = ConceptCallbackContext(
                    concept_name=concept_name,
                    target=definition.target,
                    interval=interval,
                    resolver=self,
                    data_source=data_source,
                    patient_ids=patient_ids,
                    kwargs=kwargs,
                )
                result = execute_concept_callback(definition.callback, tables, callback_context)
                if result is not None:
                    return result
            except NotImplementedError:
                pass
            
            # If callback not found or failed, raise error
            raise NotImplementedError(
                f"Concept '{concept_name}' relies on a concept-level callback "
                f"'{definition.callback}' that is not yet supported."
            )
        
        config = data_source.config
        
        sources = definition.for_data_source(config)
        if availability_context is not None:
            availability_context.set_sources(concept_name, sources)
        from ..hospital_mortality import MIMIC_HOSPITAL_STATUS_BINDING

        if len(sources) == 1 and sources[0].params.get("clinical_binding") == MIMIC_HOSPITAL_STATUS_BINDING:
            from .hospital_mortality import load_mimic_hospital_mortality

            return load_mimic_hospital_mortality(
                data_source, concept_name=concept_name, patient_ids=patient_ids, verbose=verbose
            )
        if not sources:
            if concept_name in _C565_RENAL_HISTORY_FIELDS:
                return renal_history_absence(concept_name, data_source)
            # 🔧 FIX: 当数据源未配置时，返回空表而不是报错
            # 这样用户可以继续提取其他概念，并在结果中看到哪些概念没有数据
            db_name = config.name if hasattr(config, 'name') else 'unknown'
            default_id_cols = _default_id_columns_for_db(db_name)
            
            # 记录友好的警告信息
            warn_key = (str(db_name), str(concept_name))
            if warn_key not in _MISSING_SOURCE_WARNED:
                logger.info(
                    f"⚠️  Concept '{concept_name}' has no data source configured in database '{db_name}'; returning an empty result."
                    f"(expected: this feature may not be available in this database)"
                )
                _MISSING_SOURCE_WARNED.add(warn_key)
            
            empty_df = pd.DataFrame(columns=default_id_cols + ['charttime', concept_name])
            if definition.class_name in ("chr_cncpt", "fct_cncpt"):
                # Preserve unavailable text receipts across Parquet (R5-SIC-015).
                empty_df[concept_name] = pd.Series(dtype="string")
            return ICUTable(
                data=empty_df,
                id_columns=default_id_cols,
                index_column='charttime',
                value_column=concept_name,
            )

        # GU irrigant input is a signed summand, not a negative urine volume.
        # Bounds belong to the combined patient/time total in both loaders.
        signed_sum_bounds = any(
            source.callback == "mimic_urine_output" for source in sources
        )
        native_mimic_urine = (
            signed_sum_bounds
            and interval is None
            and config.name in {"mimic", "mimic_demo"}
        )
        if signed_sum_bounds:
            signed_aggregator = self._coerce_final_aggregator(aggregator)
            if signed_aggregator in (None, "auto"):
                signed_aggregator = self._coerce_final_aggregator(definition.aggregate)
            if signed_aggregator != "sum":
                raise ValueError("Signed irrigation volumes require sum aggregation")

        frames: List[pd.DataFrame] = []
        id_columns: List[str] = []
        index_column: Optional[str] = None
        unit_column: Optional[str] = None
        # Time axis of the first empty source, used only when every source is
        # empty (an empty time series must stay a time series).
        empty_source_index_column: Optional[str] = None
        time_columns: List[str] = []
        _duckdb_source_count = 0  # 🚀 跟踪 DuckDB 预聚合源数量
        
        # 🔧 提取数据库名称，用于后续的数据库特定处理
        db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''

        # 🔧 REFACTOR 2026-06: 跨源池化决策收敛到单一策略函数（pooling.compute_pooling_decision）。
        # 历史上这里有三段内联代码分别计算 _block_duckdb_value_transform /
        # _block_duckdb_same_table / _block_duckdb_multi_numeric，散落难审计、易回归。
        # 现统一由 pooling 模块计算（语义逐字等价，见 tests/core/test_ricu_alignment.py），
        # 目的都是：当一个概念有多个数值源时，禁用 DuckDB 每源预聚合，避免
        # median-of-medians，让 change_interval 做一次性跨源池化（匹配 R ricu）。
        from ..runtime.pooling import compute_pooling_decision
        _pool_decision = compute_pooling_decision(sources)
        _block_duckdb_value_transform = _pool_decision.block_value_transform
        _block_duckdb_same_table = _pool_decision.block_same_table
        _block_duckdb_multi_numeric = _pool_decision.block_multi_numeric
        # Ranked measurement channels (e.g. arterial line over cuff MAP) are
        # stamped per source here and selected per hour after alignment.
        from .source_channel import validate_sources as _validate_channel_sources

        _select_channels = _validate_channel_sources(definition, sources)
        # Keep source timestamps through ranking and mixed-window union.
        source_name = config.name.removesuffix("_demo")
        native_mimic_sampling = (
            source_name == "mimic" and concept_name == "samp" and interval is None
        )
        join_clock = kwargs.get("_recursive_source_clock")
        preserve_source_clock = not align_to_admission and (
            join_clock
            or native_mimic_sampling
            or concept_name in _MIMIC_SOURCE_CLOCK_OPERANDS.get(source_name, ())
        )

        def _normalize_join_clock(frame):
            time = frame.get(index_column)
            if join_clock == "admission" and pd.api.types.is_datetime64_any_dtype(time):
                return self._align_time_to_admission(
                    frame, data_source, id_columns, index_column, clip_icu_episode=False
                )
            return frame
        # A static concept (weight) selects its channel once per patient.
        _channel_per_stay = getattr(definition, "target", None) == "id_tbl"
        if _select_channels:
            from .source_channel import one_source_per_channel

            if one_source_per_channel(sources):
                # Each ranked channel is one source, so a per-source hourly
                # aggregate (with the requested aggregator, on the
                # admission-relative grid) is that channel's value and the
                # hourly selection then picks one channel: no pooled median
                # is formed, so the raw-pooling block does not apply.
                _block_duckdb_same_table = False
                _block_duckdb_multi_numeric = False

        for source in sources:
            if source.callback == "transform_fun(miiv_age)" and kwargs.get("raw_age"):
                source = replace(source, callback=None)
            hirid_analytes = None
            if source.callback == _FAMILY_C_EXACT_GAP and config.name == "hirid":
                hirid_analytes = {
                    code: analyte
                    for analyte in ("na", "cl", "bicar")
                    for component in self.dictionary[analyte].for_data_source(config)
                    for code in component.ids
                }
                source = replace(source, ids=list(hirid_analytes))
            _convert_unit_callback_for_duckdb = False  # 每个 source 重置
            use_duckdb_aggregation = False  # 每个 source 重置
            _sql_row_bounded_sum = False  # 每个 source 重置
            if source.class_name == "fun_itm":
                return self._load_fun_item(
                    concept_name,
                    definition,
                    source,
                    data_source,
                    aggregator=aggregator,
                    patient_ids=patient_ids,
                    **kwargs,  # Pass kwargs to fun_item
                )

            if source.table is None:
                raise NotImplementedError(
                    f"Concept '{concept_name}' relies on a functional item "
                    "that is not yet supported."
                )

            if source.ids is not None and not source.sub_var:
                raise ValueError(
                    f"Concept '{concept_name}' requires 'sub_var' when specifying ids."
                )
            
            if hasattr(source, 'regex') and source.regex and not source.sub_var:
                raise ValueError(
                    f"Concept '{concept_name}' requires 'sub_var' when specifying regex."
                )
            
            table_cfg = data_source.config.get_table(source.table)
            defaults = table_cfg.defaults
            
            # 🚀 rgx_itm 预匹配优化：对于有 regex 但没有 ids 的概念（rgx_itm 类型），
            # 在加载全表之前，先用 DuckDB DISTINCT 查询 sub_var 唯一值做正则预匹配。
            # 如果无匹配则直接跳过（节省数秒），有匹配则转化为精确 ids 过滤器利用谓词下推。
            _rgx_pre_matched_ids = None  # 保存预匹配结果，供后续 regex 过滤使用
            if (getattr(source, 'regex', None) and source.sub_var and 
                source.ids is None and hasattr(storage, 'resolve_loader_from_disk')):
                try:
                    import re as _re_module
                    # 使用实例级缓存：同一表的 DISTINCT 值只查询一次
                    _distinct_cache_key = (source.table, source.sub_var)
                    if not hasattr(self, '_rgx_distinct_cache'):
                        self._rgx_distinct_cache = {}
                    
                    if _distinct_cache_key in self._rgx_distinct_cache:
                        _all_vals = self._rgx_distinct_cache[_distinct_cache_key]
                    else:
                        _table_path = storage.resolve_loader_from_disk(source.table)
                        # The pre-match reads the policy's validated set (a set of
                        # DISTINCT values: the file order does not matter).
                        _rgx_files = (
                            storage.resolve_target_files(source.table, loader=_table_path)
                            if isinstance(_table_path, Path) and _table_path.suffix.lower() not in {'.csv', '.gz'}
                            else ()
                        )
                        if _rgx_files:
                            import duckdb as _ddb
                            _con = duckdb_spill.connect()
                            _rgx_list = ", ".join(f"'{_duckdb_path(_f)}'" for _f in _rgx_files)
                            _sub_var_col = source.sub_var
                            _distinct_vals = _con.execute(
                                f"SELECT DISTINCT \"{_sub_var_col}\" FROM read_parquet([{_rgx_list}], hive_partitioning=true) WHERE \"{_sub_var_col}\" IS NOT NULL"
                            ).fetchdf()
                            _con.close()
                            _all_vals = _distinct_vals[_sub_var_col].astype(str).tolist() if len(_distinct_vals) > 0 else []
                        else:
                            _all_vals = None  # 无法解析路径，跳过优化
                        self._rgx_distinct_cache[_distinct_cache_key] = _all_vals
                    
                    if _all_vals is not None:
                        if len(_all_vals) == 0:
                            frame = pd.DataFrame()
                            continue
                        _pattern = _re_module.compile(source.regex, _re_module.IGNORECASE)
                        _matched_vals = [v for v in _all_vals if _pattern.search(v)]
                        
                        if _matched_vals:
                            _rgx_pre_matched_ids = _matched_vals
                            if verbose or DEBUG_MODE:
                                print(f"   🔍 rgx_itm 预匹配: {len(_all_vals)} 个唯一值中匹配到 {len(_matched_vals)} 个")
                        else:
                            if verbose or DEBUG_MODE:
                                print(f"   ⏭️  rgx_itm 预匹配: {len(_all_vals)} 个唯一值中无匹配 (regex='{source.regex}')，跳过")
                            frame = pd.DataFrame()
                            continue
                except StorageIntegrityError:
                    raise
                except Exception as _rgx_err:
                    if DEBUG_MODE:
                        print(f"   ⚠️  rgx_itm 预匹配失败 ({_rgx_err})，回退到全表加载")
            
            # Build filters for sub_var (only for ids, NOT regex)
            # Regex filtering is handled later after table loading (see line ~1428)
            filters = []
            # 如果 rgx_itm 预匹配成功，使用匹配到的值作为精确 IN 过滤器
            if _rgx_pre_matched_ids is not None:
                filters.append(FilterSpec(
                    column=source.sub_var,
                    op=FilterOp.IN,
                    value=_rgx_pre_matched_ids,
                ))
            elif source.ids is not None:
                filters.append(FilterSpec(
                    column=source.sub_var,
                    op=FilterOp.IN,
                    value=source.ids,
                ))
            
            # 修复：添加患者过滤器
            # 即使 defaults.id_var 为 None，仍尝试添加患者过滤器
            # 对于 MIMIC-IV hosp 表（如 microbiologyevents），使用 subject_id
            # 对于 eICU 表，使用 patientunitstayid
            effective_id_var = defaults.id_var
            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
            
            if patient_ids:
                # 🔧 FIX 2026-02-08: 始终检查特殊表，覆盖 defaults.id_var
                # MIMIC-III/MIMIC-IV 的 hospital tables (labevents等) 需要使用 subject_id 过滤
                # 因为这些表没有 stay_id/icustay_id 列，需要通过 hadm_id join icustays
                
                if source.table == 'labevents' and db_name in ['mimic', 'miiv', 'mimic_demo']:
                    # 🔧 MIMIC-III/IV labevents 需要使用 subject_id 过滤
                    # datasource 会通过 hadm_id join icustays 补全 icustay_id/stay_id
                    effective_id_var = 'subject_id'
                elif source.table == 'services' and db_name in ['mimic', 'miiv', 'mimic_demo']:
                    # services 表使用 stay_id/icustay_id，datasource 会自动转换为 hadm_id
                    effective_id_var = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
                elif source.table in ['microbiologyevents', 'd_labitems', 'prescriptions', 'emar'] and db_name in ['mimic', 'miiv', 'mimic_demo']:
                    # 其他 hosp 表使用 subject_id（emar 无 id_var 默认值，否则整表读取）
                    effective_id_var = 'subject_id'
                elif not effective_id_var:
                    # 如果没有配置 id_var，尝试检测常见的ID列
                    if db_name in ['eicu', 'eicu_demo']:
                        # eICU使用patientunitstayid
                        effective_id_var = 'patientunitstayid'
                    elif db_name in ['aumc']:
                        # AUMC使用admissionid
                        effective_id_var = 'admissionid'
                    elif db_name in ['hirid']:
                        # HiRID使用patientid
                        effective_id_var = 'patientid'
                    elif source.table in ['patients', 'admissions']:
                        # MIMIC-IV patients/admissions 表使用 subject_id
                        effective_id_var = 'subject_id'
                    elif source.table in ['inputevents', 'chartevents', 'outputevents', 'procedureevents']:
                        # MIMIC-IV icu表使用stay_id
                        effective_id_var = _default_id_columns_for_db(db_name)[0]
                
                if effective_id_var:
                    # 🔗 自动扩展 patient_ids：如果用户只提供了 stay_id 但表需要 subject_id（或反之），
                    # 自动查询 icustays 获取映射关系
                    expanded_patient_ids = self._expand_patient_ids(
                        patient_ids, 
                        effective_id_var, 
                        data_source,
                        verbose=verbose
                    )
                    
                    # DEBUG
                    # patient_ids可能是dict(包含stay_id和subject_id)或列表
                    if isinstance(expanded_patient_ids, dict):
                        # 使用对应列的ID
                        id_values = expanded_patient_ids.get(effective_id_var)
                        
                        # DEBUG
                        if id_values is not None:
                            # ✅ 关键修复：对于 hospital tables（如 labevents），如果使用 subject_id 过滤
                            # 需要在 metadata 中保存原始的 stay_id/icustay_id，供 datasource 在 join 后精确过滤
                            metadata = None
                            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                            hospital_tables = ['labevents', 'prescriptions', 'microbiologyevents', 'emar', 'pharmacy']
                            
                            # 🔧 FIX 2026-02-08: 同时支持 MIMIC-III 和 MIMIC-IV
                            # MIMIC-IV 使用 stay_id，MIMIC-III 使用 icustay_id
                            if (db_name in ['miiv', 'mimic_demo', 'mimic', 'nwicu'] and
                                source.table in hospital_tables and 
                                effective_id_var == 'subject_id'):
                                # 确定目标 ID 列名
                                target_id_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
                                if target_id_col in expanded_patient_ids:
                                    original_stay_ids = expanded_patient_ids.get(target_id_col)
                                    if original_stay_ids:
                                        metadata = {'original_stay_ids': original_stay_ids}
                                        if DEBUG_MODE:
                                            print(f"   💾 在 subject_id 过滤器中附加原始 {target_id_col}: {len(original_stay_ids)} 个")
                            
                            filters.append(
                                FilterSpec(
                                    column=effective_id_var,
                                    op=FilterOp.IN,
                                    value=id_values,
                                    metadata=metadata,
                                )
                            )
                    else:
                        # 原有逻辑：expanded_patient_ids 是列表（理论上不会到这里，因为已经转换为dict了）
                        filters.append(
                            FilterSpec(
                                column=effective_id_var,
                                op=FilterOp.IN,
                                value=expanded_patient_ids,
                            )
                        )
            
            # 🔄 表级缓存策略：
            # - 缓存键：(表名, 患者ID过滤器)
            # - 不包括 sub_var/ids 过滤器，因为不同概念可能有不同的 sub_var 过滤
            # - 缓存 ICUTable 对象（包含元数据）
            # - 从缓存加载后，仍需应用 sub_var/ids 过滤器
            
            # 分离患者ID过滤器和其他过滤器
            patient_filter_in_filters = None
            other_filters_list = []
            for f in filters:
                # 判断是否为患者ID过滤器（使用 effective_id_var 或常见的 ID 列）
                is_patient_filter = (
                    f.op == FilterOp.IN and
                    _is_patient_id_filter_column(f.column, effective_id_var)
                )
                if is_patient_filter:
                    patient_filter_in_filters = f
                else:
                    other_filters_list.append(f)
            
            # 创建缓存键
            patient_filter_key = None
            if patient_filter_in_filters:
                # 使用sorted tuple作为key
                patient_filter_key = (
                    patient_filter_in_filters.column,
                    tuple(sorted(patient_filter_in_filters.value))
                )
            
            cache_key = (source.table, patient_filter_key, native_mimic_urine)
            
            # 跳过需要特殊处理表的缓存
            # labevents/admissions等需要subject_id→stay_id映射，缓存会保存映射前的数据导致patient过滤失效
            skip_cache_for_special_tables = source.table in ['labevents', 'microbiologyevents', 'inputevents', 'admissions']
            
            # 尝试从缓存获取
            cached_table = None
            if not skip_cache_for_special_tables:
                with self._cache_lock:
                    cached_table = self._table_cache.get(cache_key)
                    if cached_table is not None:
                        self._cache_touch('table', cache_key)
            # A table's default projection can omit a wide-table value column
            # (e.g. CVP). Reload with this source's projection in that case.
            cached_required = source.params.get("extra_vars", [])
            cached_required = [cached_required] if isinstance(cached_required, str) else list(cached_required)
            cached_required = {column for column in [source.value_var, source.dur_var, *cached_required] if column}
            scoped_chart = source.table == "chartevents" and (
                crrt_only or kwargs.get("_scoped_kdigo_charts")
            )
            if scoped_chart:
                cached_required |= {"stay_id", "itemid", "charttime"}
            if sicdb_minute_rows_apply(getattr(getattr(data_source, 'config', None), 'name', ''), source.table, kwargs, interval):
                cached_required |= set(SICDB_MINUTE_COLUMNS)
            if kwargs.get("rrt_definition") == "crrt_only":
                cached_required.update(f.column for f in other_filters_list)
            if cached_table is not None and not cached_required.issubset(cached_table.data.columns):
                cached_table = None
            if cached_table is not None:
                if verbose or DEBUG_MODE:
                    if DEBUG_MODE: print(f"   ♻️  使用缓存的表: {source.table} (跳过 {len(patient_filter_in_filters.value) if patient_filter_in_filters else 0} 个患者的加载)")
                # 从缓存获取ICUTable对象
                frame = cached_table.data.copy()
                
                if DEBUG_MODE:
                    print(f"   🔍 缓存数据: {len(frame)} 行, 列={list(frame.columns)[:5]}")
                
                # 应用其他过滤器（如 sub_var/ids）
                for f in other_filters_list:
                    before_count = len(frame)
                    frame = f.apply(frame)
                    if DEBUG_MODE:
                        print(f"   缓存分支过滤 {f.column}: {before_count:,} → {len(frame):,} 行")
                
                # 重新构建 table 对象（使用过滤后的 frame）
                table = ICUTable(
                    data=frame,
                    id_columns=cached_table.id_columns,
                    index_column=cached_table.index_column,
                    value_column=cached_table.value_column,
                    unit_column=cached_table.unit_column,
                )
                
                if concept_name == "urine":
                    from ..scores.urine_output import retain_availability_lag

                    retain_availability_lag(frame, db_name, table.index_column)

                # 🔧 FIX: HiRID缓存分支时间转换
                # 缓存的数据保留原始datetime格式，需要在使用时转换为相对小时数
                # 这确保从缓存加载的概念也能正确处理时间
                # 🚀 但是跳过 general 表本身，它不需要时间转换
                if db_name == 'hirid' and source.table != 'general':
                    time_col = table.index_column or 'datetime'
                    if time_col in frame.columns and pd.api.types.is_datetime64_any_dtype(frame[time_col]):
                        try:
                            # 加载general表获取入院时间
                            general = data_source.load_table('general', verbose=False)
                            if hasattr(general, 'data'):
                                general_df = general.data
                            else:
                                general_df = general
                            
                            if 'admissiontime' in general_df.columns and 'patientid' in general_df.columns:
                                # 获取目标患者的入院时间
                                target_patient_ids = frame['patientid'].unique().tolist()
                                adm_df = general_df[general_df['patientid'].isin(target_patient_ids)][['patientid', 'admissiontime']].copy()
                                adm_df['admissiontime'] = pd.to_datetime(adm_df['admissiontime'], errors='coerce')
                                
                                # 确保datetime列没有时区信息（与admissiontime对齐）
                                if frame[time_col].dt.tz is not None:
                                    frame[time_col] = frame[time_col].dt.tz_localize(None)
                                
                                # 合并入院时间
                                frame = frame.merge(adm_df, on='patientid', how='left')
                                
                                # 计算相对小时数：(datetime - admissiontime) / 3600
                                if 'admissiontime' in frame.columns:
                                    frame[time_col] = (frame[time_col] - frame['admissiontime']).dt.total_seconds() / 3600.0
                                    frame = frame.drop(columns=['admissiontime'])
                                    
                                    # 更新 table 对象
                                    table = ICUTable(
                                        data=frame,
                                        id_columns=cached_table.id_columns,
                                        index_column=cached_table.index_column,
                                        value_column=cached_table.value_column,
                                        unit_column=cached_table.unit_column,
                                    )
                                    
                                    if verbose or DEBUG_MODE:
                                        print(f"   🕐 [HiRID缓存] 时间转换: {time_col} 从datetime → 相对小时数")
                        except StorageIntegrityError:
                            raise
                        except Exception as e:
                            if DEBUG_MODE:
                                print(f"   ⚠️  [HiRID缓存] 时间转换失败: {e}")
            else:
                # 从数据源加载
                try:
                    # 🔧 构建需要的列列表：基于 source 的 value_var, sub_var, unit_var, index_var
                    # 这确保了像 eICU vitalperiodic 的 sao2 等特定值列会被加载
                    extra_columns: List[str] = []
                    if getattr(source, 'sub_var', None):
                        extra_columns.append(source.sub_var)
                    if getattr(source, 'value_var', None):
                        extra_columns.append(source.value_var)
                    if getattr(source, 'index_var', None):
                        extra_columns.append(source.index_var)
                    if getattr(source, 'dur_var', None):
                        extra_columns.append(source.dur_var)
                    if getattr(source, 'unit_var', None):
                        extra_columns.append(source.unit_var)
                    # Some callbacks need a second, explicitly declared source column
                    # to interpret the value column. Keep this generic and
                    # dictionary-owned instead of teaching the loader callback names.
                    source_extra_vars = source.params.get("extra_vars", [])
                    if isinstance(source_extra_vars, str):
                        source_extra_vars = [source_extra_vars]
                    if not isinstance(source_extra_vars, (list, tuple)):
                        raise TypeError(
                            "Concept source 'extra_vars' must be a string or a list of strings"
                        )
                    for extra_var in source_extra_vars:
                        if not isinstance(extra_var, str) or not extra_var.strip():
                            raise TypeError(
                                "Concept source 'extra_vars' entries must be non-empty strings"
                            )
                        extra_columns.append(extra_var)
                    if concept_name == "urine":
                        from ..scores.urine_output import availability_fields

                        extra_columns.extend(availability_fields(db_name))
                    extra_columns = list(dict.fromkeys(extra_columns))
                    
                    # 🚀 DuckDB层聚合优化：对有分桶目录的表直接在DuckDB中降采样
                    # 支持所有数据库（AUMC/HiRID/MIIV/MIMIC/SIC/eICU），只要表有分桶目录
                    # 性能提升：MIIV 6 vitals 50 patients 从 545s → ~10s
                    db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                    _sicdb_minutes = sicdb_minute_rows_apply(db_name, source.table, kwargs, interval)
                    if _sicdb_minutes:
                        extra_columns = list(dict.fromkeys([*extra_columns, *SICDB_MINUTE_COLUMNS]))
                    use_duckdb_aggregation = False
                    _convert_unit_callback_for_duckdb = False
                    _convert_unit_factor = None
                    _convert_unit_op = None
                    _convert_unit_filter = None
                    
                    # 通用检查：表是否由 parquet 承载 + 源是否有 sub_var + ids + 无复杂 callback
                    # The DuckDB loaders read any parquet source through
                    # resolve_target_files, so a single file, a flat directory
                    # and a bucket cache take the same path.  Choosing the
                    # path by layout made float32/float64 results, and so the
                    # exported bytes, depend on storage (lead-r13, class a).
                    # Absence is an empty tuple; a layout error (for example
                    # an incomplete bucket) must fail, never switch the path.
                    _resolve_files = getattr(storage, 'resolve_target_files', None)
                    files = _resolve_files(source.table) if _resolve_files else ()
                    _has_bucket_dir = bool(files)
                    if scoped_chart and files:
                        raw_cols = data_source._get_parquet_columns_for_files(files)
                        if not cached_required.issubset(raw_cols):
                            if availability_context is not None:
                                availability_context.record_source_unavailable(
                                    concept_name, source.table
                                )
                            continue
                    
                    # 🚀 DuckDB 可内联回调检测
                    _is_percent_as_numeric = False
                    _is_set_val_na = False
                    _is_fahr_to_cels = False
                    _is_transform_binary_op = False  # 🚀 transform_fun(binary_op(...))
                    _transform_binary_op_operator = None  # '*', '/', '+', '-'
                    _transform_binary_op_value = None     # numeric factor
                    _is_mimic_urine_output = False
                    _is_aumc_urine_output = False
                    _duckdb_value_transform = None  # SQL transform expression
                    
                    if _has_bucket_dir:
                        has_sub_var = getattr(source, 'sub_var', None) is not None
                        has_callback = getattr(source, 'callback', None) is not None
                        is_convert_unit = (
                            has_callback and isinstance(source.callback, str) and
                            source.callback.strip().startswith('convert_unit(')
                        )
                        # 🚀 检测 transform_fun(percent_as_numeric) — 可内联到 DuckDB
                        _is_percent_as_numeric = (
                            has_callback and isinstance(source.callback, str) and
                            source.callback.strip() == 'transform_fun(percent_as_numeric)'
                        )
                        _is_mimic_urine_output = (
                            has_callback
                            and isinstance(source.callback, str)
                            and source.callback.strip() == "mimic_urine_output"
                        )
                        _is_aumc_urine_output = (
                            has_callback
                            and isinstance(source.callback, str)
                            and source.callback.strip() == "aumc_urine_output"
                        )
                        # 🚀 检测 transform_fun(binary_op(`*`, N)) — 简单乘除可内联到 DuckDB
                        # 例: o2sat AUMC item 12311 callback='transform_fun(binary_op(`*`, 100))'
                        if (has_callback and isinstance(source.callback, str) and
                                source.callback.strip().startswith('transform_fun(binary_op(')):
                            import re as _re_tfm
                            _tfm_match = _re_tfm.match(
                                r"transform_fun\(binary_op\(`([*/+-])`,\s*([0-9.]+)\)\)",
                                source.callback.strip()
                            )
                            if _tfm_match:
                                _is_transform_binary_op = True
                                _transform_binary_op_operator = _tfm_match.group(1)
                                _transform_binary_op_value = float(_tfm_match.group(2))
                        _mimic_hospital_tables = {'prescriptions', 'labevents', 'microbiologyevents', 'emar', 'pharmacy', 'services'}
                        _needs_hadm_to_stay_mapping = (
                            db_name in ('miiv', 'miiv_demo', 'mimic', 'mimic_demo')
                            and source.table in _mimic_hospital_tables
                        )
                        # 🔧 FIX: id_tbl 概念（height, weight 等）需要 per-patient 聚合，不适合 DuckDB 的 per-hour GROUP BY
                        _target = getattr(definition, 'target', 'ts_tbl')
                        # 🔧 eICU nursecharting 暂不启用 DuckDB（string itemid）
                        _skip_db_duckdb = (
                            (db_name in ('eicu', 'eicu_demo') and source.table == 'nursecharting')
                            or (db_name == 'hirid' and source.table == 'pharma')
                        )
                        # 🚀 使用 regex 预匹配的 IDs 作为 source.ids 的补充
                        _effective_ids = source.ids
                        if not _effective_ids and _rgx_pre_matched_ids:
                            _effective_ids = _rgx_pre_matched_ids
                        # 🚀 扩展 DuckDB 判定逻辑：接受 percent_as_numeric/set_val_na/fahr_to_cels/binary_op 回调
                        # 但多源概念的 value_transform 会被禁止（防止 median-of-medians）
                        _can_inline_callback = (
                            not has_callback
                            or is_convert_unit
                            or _is_percent_as_numeric
                            or _is_transform_binary_op
                            or _is_mimic_urine_output
                            or _is_aumc_urine_output
                        )
                        if _block_duckdb_value_transform and (
                            _is_percent_as_numeric
                            or is_convert_unit
                            or _is_transform_binary_op
                            or _is_mimic_urine_output
                            or _is_aumc_urine_output
                        ):
                            # 多源 value_transform：禁止内联，回退到 Python 回调路径
                            _can_inline_callback = not has_callback
                        # 🔧 FIX 2026-05: 同表多源时禁用 DuckDB 预聚合
                        # 让 change_interval 做一次性跨源 MEDIAN（匹配 R ricu 的 pooled 行为）
                        if _block_duckdb_same_table or _block_duckdb_multi_numeric:
                            _can_inline_callback = False
                        # Declared row filters (excluded statuses, exclude_regex,
                        # require_empty_var) act on raw rows; a pre-aggregated
                        # frame no longer has them (2026-11-04 audit round 3).
                        if any(
                            source.params.get(_key)
                            for _key in ("excluded_statuses", "exclude_regex", "require_regex", "require_empty_var", "deduplicate_by", "source_item_columns", "specimen_status")
                        ):
                            _can_inline_callback = False
                        if preserve_source_clock:
                            _can_inline_callback = False
                        if signed_sum_bounds and interval is None:
                            # Preserve native timestamps when no grid is requested.
                            _can_inline_callback = False
                        if _sicdb_minutes:
                            # The minute values are in rawdata, which the SQL
                            # aggregation does not read.
                            _can_inline_callback = False
                        # id_tbl concepts always take the raw path. The former DuckDB fast path
                        # (directory/bucketed tables only) read the string ``value`` column instead
                        # of the table's val_var and took MEDIAN before the concept bounds, so a
                        # stay's weight/height depended on the storage layout (lead-r13, class a).
                        # Raw audit observations must reach QC before SQL aggregation.
                        if aggregator is not False and has_sub_var and _can_inline_callback and _effective_ids and _target != 'id_tbl' and not _skip_db_duckdb and duckdb_aggregation_enabled():
                            itemids = list(_effective_ids) if hasattr(_effective_ids, '__iter__') else [_effective_ids]
                            use_duckdb_aggregation = len(itemids) > 0
                            if is_convert_unit and use_duckdb_aggregation:
                                _convert_unit_callback_for_duckdb = True
                                import re as _re
                                _cb = source.callback.strip()
                                _m = _re.match(r"convert_unit\((.+)\)", _cb, _re.DOTALL)
                                if _m:
                                    _args_str = _m.group(1)
                                    _args = []
                                    _lvl, _cur = 0, []
                                    for _ch in _args_str:
                                        if _ch == '(': _lvl += 1
                                        elif _ch == ')': _lvl -= 1
                                        elif _ch == ',' and _lvl == 0:
                                            _args.append(''.join(_cur).strip())
                                            _cur = []
                                            continue
                                        _cur.append(_ch)
                                    if _cur: _args.append(''.join(_cur).strip())
                                    _bm = _re.match(r"binary_op\(`(.+?)`,\s*(.+)\)", _args[0].strip()) if _args else None
                                    if _bm:
                                        _convert_unit_op = _bm.group(1)
                                        try: _convert_unit_factor = float(_bm.group(2))
                                        except Exception: pass
                                    # 🚀 检测 set_val(NA) 和 fahr_to_cels
                                    elif _args:
                                        _first_arg = _args[0].strip()
                                        if _first_arg == 'set_val(NA)':
                                            _is_set_val_na = True
                                        elif _first_arg == 'fahr_to_cels':
                                            _is_fahr_to_cels = True
                                    _convert_unit_filter = _args[2].strip().strip("'\"") if len(_args) > 2 else None
                                # 🚀 set_val(NA) / fahr_to_cels 可内联到 DuckDB
                                if _convert_unit_factor is None:
                                    if _is_set_val_na or _is_fahr_to_cels:
                                        _convert_unit_callback_for_duckdb = True
                                        # value_transform will be built below after value_col is known
                                    else:
                                        _convert_unit_callback_for_duckdb = False
                                        use_duckdb_aggregation = False
                            if _is_percent_as_numeric and use_duckdb_aggregation:
                                _convert_unit_callback_for_duckdb = True
                                # value_transform will be built below after value_col is known
                            if _is_transform_binary_op and use_duckdb_aggregation:
                                _convert_unit_callback_for_duckdb = True
                                # value_transform will be built below after value_col is known
                            if (
                                _is_mimic_urine_output
                                or _is_aumc_urine_output
                            ) and use_duckdb_aggregation:
                                _convert_unit_callback_for_duckdb = True
                    
                    load_source_table = _family_c_source_loader(data_source.load_table, source.callback)
                    if native_mimic_urine:
                        load_source_table = functools.partial(load_source_table, _native_urine_clock=True)
                    if use_duckdb_aggregation:
                        # 使用DuckDB层聚合
                        from ..datasource import load_bucketed_table_aggregated
                        
                        # 获取value列名：优先使用source.value_var，否则使用表默认值
                        value_col = getattr(source, 'value_var', None)
                        if not value_col:
                            # 从表配置中获取默认value_var
                            table_cfg = data_source.config.get_table(source.table)
                            value_col = table_cfg.defaults.val_var or 'value'
                        
                        # The hourly exports aggregate here at one hour even
                        # for a concept-declared one-minute grid (sealed
                        # output); only the explicit minute opt-in uses the
                        # requested grid (owner: concept/minute_resolution.py).
                        _minute_grid = minute_resolution_requested(kwargs, interval)
                        duckdb_interval = (
                            pd.to_timedelta(interval) if signed_sum_bounds or _minute_grid
                            else kwargs.get('interval', pd.Timedelta(hours=1))
                        )
                        if not signed_sum_bounds:
                            interval = duckdb_interval
                        interval_minutes = duckdb_interval.total_seconds() / 60.0 if isinstance(duckdb_interval, pd.Timedelta) else 60.0
                        
                        # 🔧 获取患者ID列表 (关键: 处理dict和list两种格式)
                        # patient_ids 可能是 dict 格式 {'patientid': [1,2,3]} 或 list 格式 [1,2,3]
                        if patient_ids is None:
                            patient_ids_list = None
                        elif isinstance(patient_ids, dict):
                            # dict格式：取第一个values
                            patient_ids_list = list(next(iter(patient_ids.values())))
                        else:
                            patient_ids_list = list(patient_ids)
                        
                        if verbose:
                            print(f"   🚀 使用DuckDB聚合优化: {source.table} itemids={len(itemids)} value_col={value_col} patients={len(patient_ids_list) if patient_ids_list else 'all'}")
                        
                        # ﻿ 构建 DuckDB 值转换表达式（用于内联回调）
                        if _is_percent_as_numeric:
                            # percent_as_numeric: strip '%', cast to numeric,
                            # and convert fractional encodings (0.21-1.00) to
                            # percent scale (21-100).
                            _percent_expr = (
                                f"TRY_CAST(REPLACE(TRIM(CAST({value_col} AS VARCHAR)), '%', '') AS DOUBLE)"
                            )
                            _duckdb_value_transform = (
                                f"CASE WHEN ({_percent_expr}) > 0 AND ({_percent_expr}) <= 1 "
                                f"THEN ({_percent_expr}) * 100 ELSE ({_percent_expr}) END"
                            )
                        elif _is_transform_binary_op:
                            # transform_fun(binary_op(`*`, N)): 简单算术内联到 DuckDB
                            _duckdb_value_transform = f'(TRY_CAST("{value_col}" AS DOUBLE) {_transform_binary_op_operator} {_transform_binary_op_value})'
                        elif _is_mimic_urine_output:
                            item_col = source.sub_var or "itemid"
                            numeric_value = f'TRY_CAST("{value_col}" AS DOUBLE)'
                            _duckdb_value_transform = (
                                f'CASE WHEN TRY_CAST("{item_col}" AS BIGINT) = 227488 '
                                f'AND {numeric_value} > 0 THEN -1 * {numeric_value} '
                                f'ELSE {numeric_value} END'
                            )
                        elif _is_aumc_urine_output:
                            numeric_value = f'TRY_CAST("{value_col}" AS DOUBLE)'
                            repaired = (
                                f'CASE WHEN {numeric_value} > 2500 '
                                f'THEN {numeric_value} / 10.0 ELSE {numeric_value} END'
                            )
                            _duckdb_value_transform = (
                                f'CASE WHEN ({repaired}) <= 4500 '
                                f'THEN ({repaired}) END'
                            )
                        elif (_is_set_val_na or _is_fahr_to_cels) and _convert_unit_filter:
                            # 需要 unit 列匹配过滤模式 — 从表配置获取实际列名
                            _unit_var_for_duckdb = None
                            try:
                                _tcfg_for_unit = data_source.config.get_table(source.table)
                                _unit_var_for_duckdb = getattr(_tcfg_for_unit.defaults, "unit_var", None)
                            except Exception:
                                pass
                            if not _unit_var_for_duckdb:
                                _unit_var_for_duckdb = "unit"
                            if _is_set_val_na:
                                # set_val(NA): 匹配单位模式时设为 NULL
                                _duckdb_value_transform = (
                                    f'CASE WHEN regexp_matches(COALESCE(CAST("{_unit_var_for_duckdb}" AS VARCHAR), '
                                    f"''), '(?i){_convert_unit_filter}') "
                                    f'THEN NULL ELSE TRY_CAST("{value_col}" AS DOUBLE) END'
                                )
                            elif _is_fahr_to_cels:
                                # fahr_to_cels: 无条件 F→C 转换
                                # 源 itemid 已确保数据为华氏度（如 MIIV 223761/224027）
                                # 不能依赖 unit 列（可能为 NaN），否则未转换的 F 值
                                # 会被 filter_bounds(max=42) 错误丢弃
                                _duckdb_value_transform = (
                                    f'(TRY_CAST("{value_col}" AS DOUBLE) - 32.0) * 5.0 / 9.0'
                                )
                        # �🔧 FIX 2026-03: 使用调用者指定的聚合函数，而非硬编码 median
                        # 关键场景: sofa_cardio 的 MAP 子概念需要 min 聚合
                        # 如果 DuckDB 层使用 median，后续 Python 层的 min 聚合无效
                        # （因为每小时已只有1个 median 值，min(single_value) = same_value）
                        _duckdb_agg = 'median'  # 默认与 R ricu 一致
                        if isinstance(aggregator, str) and aggregator in ('min', 'max', 'mean', 'sum', 'first'):
                            _duckdb_agg = aggregator
                        
                        frame = load_bucketed_table_aggregated(
                            data_source,
                            source.table,
                            value_col,
                            itemids,
                            interval_minutes=interval_minutes,
                            patient_ids=patient_ids_list,  # 🔧 修复: 传入患者ID过滤
                            agg_func=_duckdb_agg,
                            # 2026-03-11: 在 DuckDB WHERE 中过滤 min/max（匹配 R ricu）
                            # R ricu 流程: load_id → callback → filter_bounds → change_interval → aggregate
                            # 对于 value_transform 内联回调，min/max 应用于转换后的值（在聚合表达式内部）
                            # 对于无回调概念，min/max 直接在 WHERE 子句过滤 raw value
                            value_min=None if signed_sum_bounds else definition.minimum,
                            value_max=None if signed_sum_bounds else definition.maximum,
                            include_unit=False,  # unit 不再通过 ANY_VALUE 获取
                            # 🚀 convert_unit 内联参数：在DuckDB中直接做单位转换
                            convert_unit_op=_convert_unit_op if _convert_unit_callback_for_duckdb else None,
                            convert_unit_factor=_convert_unit_factor if _convert_unit_callback_for_duckdb else None,
                            convert_unit_filter=_convert_unit_filter if _convert_unit_callback_for_duckdb else None,
                            # 🚀 通用值转换表达式（percent_as_numeric, set_val_na, fahr_to_cels）
                            value_transform=_duckdb_value_transform,
                            itemid_col=source.sub_var,
                            retain_source_time=concept_name == "urine",
                            # Clip on the raw event hour before the floor,
                            # with the same window the pandas path applies.
                            icu_window=_duckdb_icu_window(),
                            source_bounds_concept=concept_name,
                        )
                        note_duckdb_route("bucketed_single")
                        
                        if _convert_unit_callback_for_duckdb and verbose and len(frame) > 0:
                            print(f"   🔧 convert_unit DuckDB内联完成: {len(frame):,} 行")
                        
                        # 2026-03-11: 移除 AUMC 早期 filter_bounds（不再需要）
                        # 现在 DuckDB 池化所有 itemid 后直接聚合（匹配 R ricu），
                        # 标准 filter_bounds 在 change_interval 之后执行（~L3839）
                        
                        # 创建ICUTable对象
                        # 确定输出列名（匹配 load_bucketed_table_aggregated 的输出）
                        if db_name == 'aumc':
                            _duckdb_id_col = 'admissionid'
                            _duckdb_time_col = 'measuredat_minutes'
                        elif db_name == 'hirid':
                            _duckdb_id_col = 'patientid'
                            _duckdb_time_col = 'charttime'
                        elif db_name in ('mimic', 'mimic_demo'):
                            _duckdb_id_col = 'icustay_id'
                            _duckdb_time_col = 'charttime'
                        elif db_name in ('sic', 'sic_demo'):
                            _duckdb_id_col = 'CaseID'
                            _duckdb_time_col = 'charttime'
                        elif db_name in ('eicu', 'eicu_demo'):
                            _duckdb_id_col = 'patientunitstayid'
                            _duckdb_time_col = 'charttime'
                        elif db_name in ('miiv', 'nwicu'):
                            # The DuckDB loader already maps MIIV laboratory
                            # subject/hospital IDs onto ICU stays. Wrapping its
                            # output with the raw table's subject_id loses that
                            # identity for a standalone laboratory concept.
                            _duckdb_id_col = 'stay_id'
                            _duckdb_time_col = 'charttime'
                        else:
                            _table_cfg = data_source.config.get_table(source.table)
                            _duckdb_id_col = (
                                _table_cfg.defaults.id_var or 'stay_id'
                            )
                            _duckdb_time_col = 'charttime'
                        
                        table = ICUTable(
                            data=frame,
                            id_columns=[_duckdb_id_col],
                            index_column=_duckdb_time_col,
                            value_column=value_col,
                        )
                        # 🚀 标记为 DuckDB 预聚合，change_interval 可跳过冗余 groupby
                        table._pre_aggregated = True
                        _duckdb_source_count += 1
                        _sql_row_bounded_sum = (
                            _duckdb_agg == 'sum'
                            and not signed_sum_bounds
                            and (definition.minimum is not None or definition.maximum is not None)
                        )
                        
                        if verbose:
                            print(f"   ✅ DuckDB聚合完成: {len(frame):,} 行")
                    elif (db_name == 'hirid' and 
                          getattr(source, 'callback', '') == 'hirid_death' and
                          source.table == 'observations'):
                        # 🚀 hirid_death 快速路径：跳过加载 115M 行原始数据
                        # 直接在 DuckDB 中 GROUP BY patientid → MAX(datetime)
                        # 然后与 general 表的 discharge_status 合并
                        import duckdb as _hd_duckdb
                        _hd_conn = duckdb_spill.connect()
                        _hd_conn.execute("SET memory_limit = '2GB'")
                        
                        # 先获取死亡患者ID
                        #
                        # This fast path is a second copy of the ``hirid_death``
                        # logic in ``callback_apply``; it had the same silent
                        # failure. Swallowing the read error left ``dead_pids``
                        # empty, which fell through to an empty frame below and
                        # reported HiRID mortality as zero. Fail closed here too,
                        # or the optimisation quietly changes the science.
                        try:
                            general_tbl = data_source.load_table('general', columns=['patientid', 'discharge_status'], verbose=False)
                            general_df = general_tbl.data if hasattr(general_tbl, 'data') else general_tbl
                            if not isinstance(general_df, pd.DataFrame):
                                general_df = pd.DataFrame(general_df)
                            if 'discharge_status' not in general_df.columns:
                                raise KeyError("general table has no 'discharge_status' column")
                            _hd_status = general_df['discharge_status'].astype(str).str.lower()
                            dead_pids = set(general_df.loc[_hd_status == 'dead', 'patientid'].unique())
                            # 2026-11-03 audit round 2 (R2-03): survivors are
                            # False at their last observation, not missing.
                            alive_pids = set(general_df.loc[_hd_status == 'alive', 'patientid'].unique())
                        except StorageIntegrityError:
                            _hd_conn.close()
                            raise
                        except TYPED_VALUE_FAILURES:
                            raise  # a typed failure keeps its type (D10D)
                        except Exception as _hd_general_exc:
                            _hd_conn.close()
                            raise ConceptExtractionUnavailable(
                                concept_id=concept_name,
                                database='hirid',
                                stage='load_general',
                                detail=(
                                    'the general table could not be read '
                                    f'({_hd_general_exc})'
                                ),
                                cause=_hd_general_exc,
                            ) from _hd_general_exc
                        
                        # 确定要查询的死亡患者列表
                        #
                        # Shared with the `callback_apply` copy so the two
                        # cannot drift on the question they answer: every guard
                        # below is about the deaths *in this cohort*, not every
                        # death in the database.
                        from .callback_apply import (
                            _refuse_untimed_deaths,
                            deaths_within_cohort,
                            hirid_observation_read_exprs,
                        )

                        _query_pids = deaths_within_cohort(dead_pids, patient_ids)
                        _alive_pids = deaths_within_cohort(alive_pids, patient_ids)
                        _hd_read_exprs = hirid_observation_read_exprs(
                            data_source
                        )

                        if _query_pids and _hd_read_exprs is None:
                            # Patients are recorded as deceased but the table
                            # that times their last observation is not there.
                            # The empty frame the old ``else`` produced is a
                            # missing input, not a cohort without deaths.
                            _hd_conn.close()
                            raise ConceptExtractionUnavailable(
                                concept_id=concept_name,
                                database='hirid',
                                stage='observations_bucket',
                                detail=(
                                    f'{len(_query_pids)} patient(s) in this '
                                    'cohort are recorded as deceased but the '
                                    'observations data are missing from both '
                                    f'{data_source.base_path / "observations_bucket"} '
                                    'and '
                                    f'{data_source.base_path / "observations"}'
                                ),
                            )
                        if (_query_pids or _alive_pids) and _hd_read_exprs is not None:
                            (
                                _hd_read_expr_fast,
                                _hd_read_expr_safe,
                                _hd_layout,
                            ) = _hd_read_exprs
                            src_ids = list(source.ids) if hasattr(source.ids, '__iter__') else [source.ids]
                            # Register dead-pid and variableid filters as DuckDB
                            # views so the planner does a true semi-join instead
                            # of an inline IN-list with thousands of literals
                            # (which slowed query planning more than scanning).
                            _hd_conn.register(
                                "_hirid_death_pids",
                                pd.DataFrame({"patientid": list(_query_pids | _alive_pids)}),
                            )
                            _hd_conn.register(
                                "_hirid_death_ids",
                                pd.DataFrame({"variableid": list(src_ids)}),
                            )
                            _hd_query_tpl = """
                                SELECT obs.patientid, MAX(obs.datetime) AS datetime
                                FROM {read_expr} AS obs
                                WHERE obs.variableid IN (SELECT variableid FROM _hirid_death_ids)
                                  AND obs.patientid IN (SELECT patientid FROM _hirid_death_pids)
                                GROUP BY obs.patientid
                            """
                            try:
                                frame = _hd_conn.execute(
                                    _hd_query_tpl.format(read_expr=_hd_read_expr_fast)
                                ).fetchdf()
                            except Exception as _hd_exc:
                                if verbose:
                                    print(
                                        f"   ⚠️  hirid_death 快速路径 schema 不一致，回退 union_by_name: {_hd_exc}"
                                    )
                                frame = _hd_conn.execute(
                                    _hd_query_tpl.format(read_expr=_hd_read_expr_safe)
                                ).fetchdf()
                            finally:
                                _hd_conn.unregister("_hirid_death_pids")
                                _hd_conn.unregister("_hirid_death_ids")
                            # The query returns one row per death it could
                            # time. A death it could not time simply does not
                            # come back, so a shortfall here lowers the
                            # reported mortality with nothing to show for it.
                            _hd_timed = (
                                set(frame['patientid']) if len(frame) else set()
                            )
                            _hd_untimed = set(_query_pids) - _hd_timed
                            # Deaths only: an untimed survivor stays missing.
                            _hd_timed = _hd_timed & set(_query_pids)
                            if _hd_untimed:
                                # Closed before the raise below: this frame is
                                # about to be left and the connection has no
                                # other owner.
                                _hd_conn.close()
                            # Total loss and partial loss are the same defect
                            # here -- deaths absent from the result, mortality
                            # reported lower than the source, no trace. One
                            # helper answers for both so the two copies of this
                            # callback cannot drift on where the line sits.
                            _refuse_untimed_deaths(
                                database='hirid',
                                concept_id=concept_name,
                                timing_ids=src_ids,
                                timed=len(_hd_timed),
                                untimed=_hd_untimed,
                            )
                            frame[concept_name] = frame['patientid'].isin(_query_pids)
                        else:
                            frame = pd.DataFrame(columns=['patientid', 'datetime', concept_name])
                        
                        _hd_conn.close()
                        
                        table = ICUTable(
                            data=frame,
                            id_columns=['patientid'],
                            index_column='datetime',
                            value_column=concept_name,
                        )
                        
                        if verbose:
                            print(f"   ✅ hirid_death 快速路径: {len(frame):,} 行")
                        
                        # 标记callback已处理，跳过后续callback
                        _convert_unit_callback_for_duckdb = True
                    elif (
                        _has_bucket_dir
                        and duckdb_aggregation_enabled()
                        and aggregator is not False
                        and interval is not None
                        and not has_sub_var
                        and not getattr(source, 'ids', None)
                        and getattr(source, 'value_var', None)
                        and not has_callback
                        and _can_inline_callback
                        and _target != 'id_tbl'
                    ):
                        logger.debug(f"🚀 Wide-table single-column DuckDB aggregation triggered: {source.table}.{source.value_var}")
                        # 🚀 Wide table single-column DuckDB aggregation
                        # eICU vitalperiodic/vitalaperiodic: column-based tables without itemid
                        # Raw loading reads ALL rows (146M+ for vitalperiodic), this does
                        # GROUP BY in DuckDB to reduce to ~2M rows before pandas processing
                        import duckdb as _wt_duckdb
                        from ..datasource import _get_duckdb_connection

                        _wt_val_var = source.value_var
                        _wt_table_cfg = data_source.config.get_table(source.table)
                        _wt_id_col = _wt_table_cfg.defaults.id_var or 'patientunitstayid'
                        _wt_time_col = _wt_table_cfg.defaults.index_var or 'observationoffset'
                        _wt_interval_minutes = interval.total_seconds() / 60.0 if hasattr(interval, 'total_seconds') else float(interval) * 60.0

                        # ``mean`` is AVG: it must reach the exact LIST collapse
                        # below, not DuckDB's order-dependent floating MEAN.
                        _wt_agg_func = 'MEDIAN'
                        if isinstance(aggregator, str) and aggregator in ('min', 'max', 'mean', 'sum'):
                            _wt_agg_func = {'min': 'MIN', 'max': 'MAX', 'mean': 'AVG', 'sum': 'SUM'}[aggregator]

                        # Find parquet files
                        _wt_table_path = storage.resolve_loader_from_disk(source.table)
                        if _wt_table_path is not None:
                            _wt_dir = Path(_wt_table_path) if not isinstance(_wt_table_path, Path) else _wt_table_path
                            # The policy's validated set, in the former glob's order.
                            # A bucket root has no top-level Parquet (the glob matched
                            # nothing) and a CSV is not Parquet: both keep the raw path.
                            _wt_files = (
                                storage.resolve_target_files(source.table, loader=_wt_dir)
                                if _wt_dir.is_dir() or _wt_dir.suffix.lower() in {'.parquet', '.pq'}
                                else ()
                            )
                            if any(_f.parent.name.startswith('bucket_id=') for _f in _wt_files):
                                _wt_files = ()
                            _wt_read = "[" + ", ".join(f"'{_duckdb_path(_f)}'" for _f in _wt_files) + "]"

                            # Patient ID filter
                            if patient_ids is None:
                                _wt_pid_list = None
                            elif isinstance(patient_ids, dict):
                                _wt_pid_list = list(next(iter(patient_ids.values())))
                            else:
                                _wt_pid_list = list(patient_ids)

                            _wt_pid_filter = ''
                            if _wt_pid_list:
                                _wt_ids_str = ','.join(str(x) for x in _wt_pid_list)
                                _wt_pid_filter = f'AND {_wt_id_col} IN ({_wt_ids_str})'

                            # Keep native minutes on the requested aggregation grid.
                            # This keeps compatibility with raw loading path — downstream
                            # time alignment and change_interval work unchanged
                            _wt_time_expr = f'FLOOR({_wt_time_col} / {_wt_interval_minutes}) * {_wt_interval_minutes}'
                            # Match ordinary loading: filter raw observations
                            # before an hourly median can conceal an outlier.
                            _wt_bounds = ''
                            if definition.minimum is not None:
                                _wt_bounds += f' AND {_wt_val_var} >= {float(definition.minimum)}'
                            if definition.maximum is not None:
                                _wt_bounds += f' AND {_wt_val_var} <= {float(definition.maximum)}'
                            # Sum and mean return the hour's terms; they are collapsed
                            # by the same order-independent sum as the pandas path.
                            _wt_exact = _wt_agg_func in ('SUM', 'AVG')
                            _wt_agg_sql = (
                                f'LIST({_wt_val_var})' if _wt_exact
                                else f'{_wt_agg_func}({_wt_val_var})'
                            )
                            _wt_query = f"""
                                SELECT {_wt_id_col},
                                       {_wt_time_expr} AS {_wt_time_col},
                                       {_wt_agg_sql} AS {_wt_val_var}
                                FROM read_parquet({_wt_read}, union_by_name=true)
                                WHERE {_wt_val_var} IS NOT NULL {_wt_pid_filter} {_wt_bounds} {{__easyicu_window__}}
                                GROUP BY {_wt_id_col}, {_wt_time_expr}
                                ORDER BY {_wt_id_col}, 2
                            """

                            if _wt_files:
                                _wt_conn = _get_duckdb_connection()
                                from ..utils.icu_window import IcuWindowSql

                                _wt_window = _duckdb_icu_window()
                                if _wt_window is not None and db_name not in {"eicu", "eicu_demo"}:
                                    raise ConceptError(
                                        f"no ICU-relative clock for an episode window on {source.table!r} ({db_name!r})"
                                    )
                                _wt_window_sql = IcuWindowSql(_wt_conn, _wt_window)
                                # eICU offsets are minutes; the raw path divides by 60.
                                _wt_window_cond = _wt_window_sql.condition(
                                    f"{_wt_time_col} / 60.0", _wt_id_col
                                )
                                _wt_query = _wt_query.replace("{__easyicu_window__}", _wt_window_cond)
                                # The bounds sit in WHERE, so out-of-bounds values
                                # never reach the result: count this read's values
                                # and in-bounds values per stay, and record them
                                # like every other bounded path (source_bounds).
                                _wt_count_query = None
                                from ..source_bounds import scope_active as _bounds_scope_active

                                if _wt_bounds and _bounds_scope_active():
                                    _wt_in_bounds = _wt_bounds.removeprefix(' AND ')
                                    _wt_count_query = f"""
                                        SELECT {_wt_id_col}, COUNT(*) AS raw,
                                               COUNT(CASE WHEN {_wt_in_bounds} THEN 1 END) AS bounded
                                        FROM read_parquet({_wt_read}, union_by_name=true)
                                        WHERE {_wt_val_var} IS NOT NULL {_wt_pid_filter} {_wt_window_cond}
                                        GROUP BY {_wt_id_col}
                                    """
                                try:
                                    _wt_counts = (
                                        _wt_conn.execute(_wt_count_query).fetchdf()
                                        if _wt_count_query is not None else None
                                    )
                                    frame = _wt_conn.execute(_wt_query).fetchdf()
                                except TYPED_VALUE_FAILURES:
                                    raise  # a typed failure keeps its type (D10D)
                                except Exception as exc:
                                    # Raw loading is not the same definition (window
                                    # clip, bounds); a failed query is a failure.
                                    from .errors import ConceptTableReadError

                                    raise ConceptTableReadError(
                                        database=db_name, table=source.table,
                                        stage="wide_table_duckdb_aggregation",
                                        detail=f"{type(exc).__name__}: {exc}", cause=exc,
                                    ) from exc
                                finally:
                                    _wt_window_sql.close()
                                note_duckdb_route("wide_single_column")
                                if _wt_counts is not None:
                                    from ..source_bounds import record_read_counts

                                    record_read_counts(
                                        database=db_name, concept=concept_name,
                                        table=source.table, stays=_wt_pid_list,
                                        frame=_wt_counts, id_column=_wt_id_col,
                                        raw_column="raw", bounded_column="bounded",
                                    )
                                if _wt_exact and _wt_val_var in frame.columns:
                                    from ..utils.exact_sum import exact_terms_to_values

                                    frame[_wt_val_var] = exact_terms_to_values(
                                        frame[_wt_val_var], 'mean' if _wt_agg_func == 'AVG' else 'sum'
                                    )

                                # An empty result is these patients' answer on this
                                # path; re-reading raw would switch the definition.
                                table = ICUTable(
                                    data=frame,
                                    id_columns=[_wt_id_col],
                                    index_column=_wt_time_col,
                                    value_column=_wt_val_var,
                                )
                                table._pre_aggregated = True
                                _sql_row_bounded_sum = _wt_agg_func == 'SUM' and bool(_wt_bounds)
                                if verbose:
                                    logger.info(f"   🚀 Wide-table single-column DuckDB aggregation: {source.table}.{_wt_val_var} -> {len(frame):,} rows")
                            else:
                                # No top-level Parquet set (a bucket root or a CSV):
                                # this table is routed to the raw path, which
                                # applies the same bounds and window.
                                table = load_source_table(
                                    source.table,
                                    columns=extra_columns if extra_columns else None,
                                    filters=filters, verbose=verbose
                                )
                                frame = table.data.copy()
                        else:
                            table = load_source_table(
                                source.table,
                                columns=extra_columns if extra_columns else None,
                                filters=filters, verbose=verbose
                            )
                            frame = table.data.copy()
                    else:
                        # 原始加载路径
                        table = load_source_table(
                            source.table, 
                            columns=extra_columns if extra_columns else None,
                            filters=filters, 
                            verbose=verbose
                        )
                        
                        frame = table.data.copy()
                    
                    if scoped_chart and not use_duckdb_aggregation:
                        if not cached_required.issubset(frame.columns):
                            raise KeyError("CRRT chart source lacks required columns")
                    if _sicdb_minutes and 'rawdata' in frame.columns:
                        frame = expand_sicdb_minute_rows(
                            frame,
                            value_column=getattr(source, 'value_var', None) or 'Val',
                            time_column=getattr(source, 'index_var', None) or table.index_column or 'Offset',
                        )
                        logger.info("SICdb minute rows %s: %s", concept_name, frame.attrs.get(SICDB_RECEIPT_ATTR))
                        table = ICUTable(
                            data=frame,
                            id_columns=table.id_columns,
                            index_column=table.index_column,
                            value_column=table.value_column,
                            unit_column=table.unit_column,
                        )

                    # 🔍 DEBUG: 检查 datasource 返回的数据（只在调试模式下显示）
                    if DEBUG_MODE and source.table in ['labevents', 'microbiologyevents', 'inputevents']:
                        has_stay_id = 'stay_id' in frame.columns
                        has_subject_id = 'subject_id' in frame.columns
                        print(f"   📊 [{source.table}] datasource返回: {len(frame)}行, stay_id={has_stay_id}, subject_id={has_subject_id}")
                        if has_stay_id:
                            print(f"       stay_id 唯一值: {frame['stay_id'].nunique()} 个")
                    # 全局调试：在加载任何表后打印 AUMC numericitems 的负时间计数（便于排查）
                    if DEBUG_MODE and source.table == 'numericitems':
                        if 'measuredat' in frame.columns:
                            try:
                                negc = int((frame['measuredat'] < 0).sum())
                                print(f"   🐞 [LOAD] {source.table}: rows={len(frame)}, neg_measuredat={negc}")
                            except Exception:
                                pass
                    
                    # 调试：检查过滤是否成功（只在调试模式下显示）
                    if DEBUG_MODE and patient_ids and table.id_columns:
                        id_col = table.id_columns[0] if table.id_columns else None
                        if id_col and id_col in frame.columns:
                            unique_ids = frame[id_col].unique()
                            print(f"   🔍 表 {source.table} 加载后: {len(frame)} 行, 唯一{id_col}: {len(unique_ids)}个")
                            if len(unique_ids) <= 10:
                                print(f"       ID列表: {sorted(unique_ids)}")
                    
                    if concept_name == "urine":
                        from ..scores.urine_output import retain_availability_lag

                        retain_availability_lag(frame, db_name, table.index_column)

                    # 🔧 HiRID特殊处理：将datetime时间转换为相对入院时间的小时数
                    # HiRID使用绝对datetime时间戳，需要从general表获取admissiontime
                    # 🚀 但是跳过 general 表本身，它不需要时间转换（admissiontime 本身就是入院时间）
                    if db_name == 'hirid' and source.table != 'general':
                        time_col = table.index_column or 'datetime'
                        if time_col in frame.columns and pd.api.types.is_datetime64_any_dtype(frame[time_col]):
                            try:
                                # 加载general表获取入院时间
                                general = data_source.load_table('general', verbose=False)
                                if hasattr(general, 'data'):
                                    general_df = general.data
                                else:
                                    general_df = general
                                
                                if 'admissiontime' in general_df.columns and 'patientid' in general_df.columns:
                                    # 获取目标患者的入院时间
                                    target_patient_ids = frame['patientid'].unique().tolist()
                                    adm_df = general_df[general_df['patientid'].isin(target_patient_ids)][['patientid', 'admissiontime']].copy()
                                    adm_df['admissiontime'] = pd.to_datetime(adm_df['admissiontime'], errors='coerce')
                                    
                                    # 确保datetime列没有时区信息（与admissiontime对齐）
                                    if frame[time_col].dt.tz is not None:
                                        frame[time_col] = frame[time_col].dt.tz_localize(None)
                                    
                                    # 合并入院时间
                                    frame = frame.merge(adm_df, on='patientid', how='left')
                                    
                                    # 计算相对小时数：(datetime - admissiontime) / 3600
                                    if 'admissiontime' in frame.columns:
                                        frame[time_col] = (frame[time_col] - frame['admissiontime']).dt.total_seconds() / 3600.0
                                        frame = frame.drop(columns=['admissiontime'])
                                        
                                        if verbose or DEBUG_MODE:
                                            print(f"   🕐 [HiRID] 时间转换: {time_col} 从datetime → 相对小时数")
                            except StorageIntegrityError:
                                raise
                            except Exception as e:
                                if DEBUG_MODE:
                                    print(f"   ⚠️  [HiRID] 时间转换失败: {e}")
                    
                    # No pre-aggregation of HiRID/AUMC frames here (lead-r13).
                    # A former performance step re-bucketed a loaded frame to
                    # hourly medians when it held more than 1,000 rows and the
                    # median gap across all patients' rows was under half the
                    # interval: whether a stay was pre-aggregated depended on
                    # which other stays shared its batch, it ran for raw
                    # (aggregator=False) and static (id_tbl) loads, and it
                    # aggregated before the concept bounds. ricu bounds each
                    # value and then aggregates once, in the shared owner below.
                    # 仅当有患者过滤器且不是特殊处理表时才缓存
                    # labevents/admissions等需要subject_id→stay_id映射，不应缓存原始subject_id级别数据
                    # 🚀 重要：使用DuckDB聚合路径时跳过缓存！因为DuckDB已经高效加载数据，
                    # 再加载一次只为缓存会导致严重性能问题（16秒 → 0.3秒的差距）
                    # 🔧 FIX 2026-02-02: MIMIC-III chartevents 使用 CSV 回退模式时跳过缓存
                    # 因为 CSV 回退需要 itemid filter，重新加载不带 filter 会失败
                    db_name_for_cache = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                    skip_cache_for_mimic3_chartevents = (db_name_for_cache == 'mimic' and source.table == 'chartevents')
                    
                    # 🚀 FIX 2026-02-09: 跳过分桶表/扁平parquet表的缓存重载！
                    # 原问题：对于分桶表(如AUMC numericitems_bucket)或扁平parquet目录，
                    # 缓存逻辑会重新加载整张表（不带itemid过滤），导致内存爆炸
                    # 例如 AUMC numericitems 5000 patients → ~2.7GB 仅为缓存
                    # 分桶/扁平parquet的单概念加载已经很快（DuckDB），每个概念独立读取
                    # 比缓存整张表更高效且内存友好
                    # A single parquet file is skipped too: a cached raw table
                    # would otherwise serve later concepts on that table past
                    # the DuckDB path, so results depended on the layout
                    # (lead-r13, class a).
                    _resolve_files = getattr(storage, 'resolve_target_files', None)
                    skip_cache_for_bucket_table = bool(
                        _resolve_files(source.table) if _resolve_files else ()
                    )
                    if skip_cache_for_bucket_table and DEBUG_MODE and verbose:
                        print(f"   ⏭️  跳过分桶/扁平parquet表缓存: {source.table}")
                    
                    if patient_filter_in_filters and not skip_cache_for_special_tables and not use_duckdb_aggregation and not skip_cache_for_mimic3_chartevents and not skip_cache_for_bucket_table:
                        # 🔧 FIX: 缓存只应用了患者过滤器的表（不包含 sub_var/itemid 过滤）
                        # 这样其他概念可以正确地从缓存中过滤出它们需要的 itemid
                        # 注意：需要确保加载的表包含所有可能需要的列（使用 value_var 参数）
                        # 对于像 vitalperiodic.sao2 这样的列，它们是通过 value_var 指定的
                        # 我们需要在缓存时确保这些列被加载
                        #
                        # 但是！我们不能缓存当前的 table.data，因为它已经应用了 itemid 过滤
                        # （例如 hr 加载时只有 itemid=220045 的数据）
                        # 所以我们需要重新加载不带 itemid 过滤的表
                        patient_only_table = data_source.load_table(
                            source.table,
                            filters=[patient_filter_in_filters],
                            verbose=False
                        )
                        self._bounded_cache_store('table', cache_key, patient_only_table)
                        if verbose:
                            if DEBUG_MODE: print(f"   💾 缓存表 {source.table}: {len(patient_filter_in_filters.value)} 个患者")
                except SourceBoundsAuditError:
                    # A failed count of the bounds drops is not an absent source.
                    raise
                except (KeyError, FileNotFoundError, ValueError) as e:
                    if availability_context is not None:
                        availability_context.record_source_unavailable(concept_name, source.table)
                    # 如果表不存在，跳过这个源
                    if DEBUG_MODE or logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"Table '{source.table}' not available: {type(e).__name__}: {str(e)[:100]}")
                    continue
            
            # MIMIC-IV 特殊处理：patients 表只有 subject_id，需要与 icustays 关联获取 stay_id
            if source.table == 'patients' and 'subject_id' in frame.columns and 'stay_id' not in frame.columns:
                try:
                    # 加载 icustays 表以获取 subject_id -> stay_id 的映射
                    icustay_filters = []
                    if patient_ids:
                        # 🔧 FIX 2026-01-26: patient_ids 可能是 dict 格式（如 {'icustay_id': [...]}）
                        # 需要支持 MIMIC-III icustay_id 和 MIMIC-IV stay_id
                        if isinstance(patient_ids, dict):
                            stay_ids = patient_ids.get('stay_id', []) or patient_ids.get('icustay_id', [])
                        else:
                            stay_ids = patient_ids
                        if stay_ids:
                            # 确定正确的 ID 列名（支持 MIMIC-III icustay_id 和 MIMIC-IV stay_id）
                            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                            id_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
                            icustay_filters.append(
                                FilterSpec(column=id_col, op=FilterOp.IN, value=stay_ids)
                            )
                    
                    icustays = data_source.load_table('icustays', filters=icustay_filters if icustay_filters else None, verbose=False)
                    # 🔧 FIX 2026-01-26: 支持 MIMIC-III icustay_id 列名
                    db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                    stay_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
                    if hasattr(icustays, 'data'):
                        icu_df = icustays.data[['subject_id', stay_col]].drop_duplicates()
                    else:
                        icu_df = icustays[['subject_id', stay_col]].drop_duplicates()
                    
                    # 与 patients 表做内连接
                    frame = frame.merge(icu_df, on='subject_id', how='inner')
                    
                    # Keep the source's ICU key for demographic exports.
                    if stay_col in frame.columns:
                        frame = frame.drop(columns=['subject_id'], errors='ignore')
                    
                    if verbose or DEBUG_MODE:
                        print(f"   🔗 patients 表与 icustays 关联: {len(frame)} 行")
                        
                    # 更新 table 对象
                    table = ICUTable(
                        data=frame,
                        id_columns=[stay_col],
                        index_column=table.index_column if table.index_column in frame.columns else None,
                        value_column=table.value_column,
                        unit_column=table.unit_column,
                    )
                except StorageIntegrityError:
                    raise
                except Exception as e:
                    if DEBUG_MODE:
                        logger.warning(f"patients table join failed: {e}")
            
            family_c_gap = source.callback in _FAMILY_C_GAP_CALLBACKS
            if family_c_gap:
                frame = _prepare_family_c_gap(frame, source.callback, hirid_analytes)

            if (data_source.config.name == 'miiv' and source.table == 'labevents'
                    and 'stay_id' not in frame.columns):
                from ..datasource import attribute_miiv_labs
                frame = attribute_miiv_labs(frame, data_source, patient_ids)
                id_columns = ['stay_id']

            # MIMIC-IV特殊处理：若表为labevents/microbiologyevents/inputevents，仅有subject_id，按时间窗口映射到对应ICU stay
            if DEBUG_MODE:
                print(f"   📊 加载后数据: {source.table}, 行数={len(frame)}, itemid过滤={source.ids}")
                if source.ids and source.sub_var and source.sub_var in frame.columns:
                    print(f"       - {source.sub_var} 唯一值: {sorted(frame[source.sub_var].unique())[:10]}")
                print(f"       - frame列: {list(frame.columns)}")
                print(f"       - frame前3行:\\n{frame.head(3)}")
            if DEBUG_MODE:
                if DEBUG_MODE: print(f"   🔍 调试 {source.table}: 'subject_id' in frame={('subject_id' in frame.columns)}, 'stay_id' in frame={('stay_id' in frame.columns)}, 'icustay_id' in frame={('icustay_id' in frame.columns)}, defaults.id_var={defaults.id_var}")
            
            # 🔧 FIX 2026-02-08: 同时支持 MIMIC-III (icustay_id) 和 MIMIC-IV (stay_id)
            has_stay_id = 'stay_id' in frame.columns or 'icustay_id' in frame.columns
            if source.table in ['labevents', 'microbiologyevents', 'inputevents'] and 'subject_id' in frame.columns and not has_stay_id:
                # 确定目标 ID 列名
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                target_id_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
                if DEBUG_MODE: print(f"   ➡️  进入 MIMIC 特殊处理: {source.table} (db={db_name}, target_id={target_id_col})")
                try:
                    # 仅加载相关stay的icustays，并携带intime/outtime用于窗口过滤
                    icustay_filters = []
                    # 保存expanded_patient_ids到当前作用域,避免后续locals()检查失效
                    # 🔧 FIX 2026-02-08: 初始化为空字典而非 None，确保后面可以正确填充
                    current_expanded_patient_ids = {}
                    
                    # 🔥 关键修复: 使用原始 stay_id/icustay_id 而不是 subject_id
                    # 这样避免加载同一患者的所有ICU入住记录
                    if patient_ids:
                        # 🔧 FIX 2026-01-26: patient_ids 可能是 dict 格式（如 {'icustay_id': [...]}）
                        # 需要提取列表形式的值，并确定正确的列名
                        if isinstance(patient_ids, dict):
                            # 确定正确的 ID 列名（支持 MIMIC-III icustay_id 和 MIMIC-IV stay_id）
                            id_col = 'stay_id'  # 默认 MIMIC-IV
                            id_vals = None
                            for key in ['stay_id', 'icustay_id', 'subject_id']:
                                if key in patient_ids and patient_ids[key]:
                                    id_col = key
                                    id_vals = patient_ids[key]
                                    break
                            if id_vals:
                                icustay_filters.append(
                                    FilterSpec(column=id_col, op=FilterOp.IN, value=id_vals)
                                )
                                # 🔧 FIX 2026-02-08: 保存 patient_ids 到 current_expanded_patient_ids 用于后续过滤
                                current_expanded_patient_ids = patient_ids.copy()
                                if DEBUG_MODE: print(f"   🎯 [icustays] 使用 {id_col} 过滤: {len(id_vals)} 个, IDs={id_vals[:5]}...")
                        else:
                            # 原有逻辑: patient_ids 是列表，使用目标 ID 列名
                            icustay_filters.append(
                                FilterSpec(column=target_id_col, op=FilterOp.IN, value=patient_ids)
                            )
                            # 🔧 FIX 2026-02-08: 保存 patient_ids 到 current_expanded_patient_ids 用于后续过滤
                            current_expanded_patient_ids = {target_id_col: patient_ids}
                            if DEBUG_MODE: print(f"   🎯 [icustays] 使用原始 {target_id_col} 过滤: {len(patient_ids)} 个, IDs={patient_ids}")
                    
                    icustays = data_source.load_table('icustays', filters=icustay_filters if icustay_filters else None, verbose=verbose)
                    if hasattr(icustays, 'data'):
                        # 包含hadm_id以便匹配同一住院的数据
                        # 🔧 FIX: 同时支持 stay_id 和 icustay_id
                        cols = ['subject_id', 'stay_id', 'icustay_id', 'hadm_id', 'intime', 'outtime']
                        icu_df = icustays.data[[c for c in cols if c in icustays.data.columns]].drop_duplicates()
                    else:
                        cols = ['subject_id', 'stay_id', 'icustay_id', 'hadm_id', 'intime', 'outtime']
                        icu_df = icustays[[c for c in cols if c in icustays.columns]].drop_duplicates()
                    
                    # 确定实际的 stay ID 列名
                    actual_stay_col = target_id_col if target_id_col in icu_df.columns else ('stay_id' if 'stay_id' in icu_df.columns else 'icustay_id')
                    if DEBUG_MODE: print(f"   ✅ [icustays] 加载后: {len(icu_df)} stays, {actual_stay_col}={sorted(icu_df[actual_stay_col].unique())[:10]}")
                    
                    # 🔥 CRITICAL FIX: 为了实现 rolling join，需要加载同一 hadm_id 下的所有 stays
                    # 这样才能正确判断数据点属于哪个 stay
                    if 'hadm_id' in icu_df.columns and 'hadm_id' in frame.columns and len(icu_df) > 0:
                        target_hadm_ids = icu_df['hadm_id'].unique().tolist()
                        # 加载同一 hadm_id 下的所有 stays（用于 rolling join 时间边界判断）
                        all_stays_in_hadm = data_source.load_table(
                            'icustays',
                            filters=[FilterSpec(column='hadm_id', op=FilterOp.IN, value=target_hadm_ids)],
                            verbose=False
                        )
                        if hasattr(all_stays_in_hadm, 'data'):
                            all_stays_df = all_stays_in_hadm.data[[c for c in cols if c in all_stays_in_hadm.data.columns]].drop_duplicates()
                        else:
                            all_stays_df = all_stays_in_hadm[[c for c in cols if c in all_stays_in_hadm.columns]].drop_duplicates()
                        
                        if len(all_stays_df) > len(icu_df):
                            if DEBUG_MODE: print(f"   🔄 [Rolling Join准备] 同一 hadm_id 下有更多 stays: {len(icu_df)} → {len(all_stays_df)}")
                            # 用完整的 stays 列表替换 icu_df，用于后续 rolling join
                            icu_df = all_stays_df

                    # 选择用于时间匹配的列
                    time_col = None
                    if index_column and index_column in frame.columns:
                        time_col = index_column
                    else:
                        # 对于 inputevents，优先使用 starttime
                        if source.table == 'inputevents':
                            for cand in ['starttime', 'charttime', 'storetime']:
                                if cand in frame.columns:
                                    time_col = cand
                                    break
                        else:
                            for cand in ['charttime', 'storetime', 'specimen_time', 'startdate']:
                                if cand in frame.columns:
                                    time_col = cand
                                    break

                    if time_col is not None:
                        # 规范时间类型
                        frame[time_col] = pd.to_datetime(frame[time_col], errors='coerce', utc=True).dt.tz_localize(None)
                        icu_df['intime'] = pd.to_datetime(icu_df['intime'], errors='coerce', utc=True).dt.tz_localize(None)
                        icu_df['outtime'] = pd.to_datetime(icu_df['outtime'], errors='coerce', utc=True).dt.tz_localize(None)

                        # 先按subject_id合并，如果有hadm_id则同时匹配
                        # 修复：只保留同一住院（hadm_id）的数据，避免混入患者其他住院的历史数据
                        if 'hadm_id' in frame.columns and 'hadm_id' in icu_df.columns:
                            # 同时匹配subject_id和hadm_id，确保只取同一次住院的数据
                            tmp = frame.merge(icu_df, on=['subject_id', 'hadm_id'], how='inner')
                        else:
                            # 如果没有hadm_id，只能按subject_id匹配（可能混入其他住院数据）
                            tmp = frame.merge(icu_df, on='subject_id', how='inner')
                        
                        # CRITICAL FIX: 实现 ricu 的 rolling join 逻辑
                        # 当同一个 hadm_id/subject_id 有多个 stay_id/icustay_id 时，数据会被复制到所有匹配的 stay
                        # 需要根据时间将数据只保留在正确的 stay 下
                        # ricu 使用 roll = -Inf (向前滚动)：数据分配给时间之后最近的 stay
                        # 🔧 FIX 2026-02-08: patient_ids 可能是 dict（如 {'icustay_id': [...]}），需要提取实际的 ID 值
                        target_stay_ids = None
                        if patient_ids:
                            if isinstance(patient_ids, dict):
                                # 从 dict 中提取实际的 ID 值
                                for key in ['stay_id', 'icustay_id', 'subject_id']:
                                    if key in patient_ids and patient_ids[key]:
                                        target_stay_ids = set(patient_ids[key])
                                        break
                            else:
                                target_stay_ids = set(patient_ids)
                        
                        # 确定合并后的 stay ID 列名
                        merged_stay_col = actual_stay_col if actual_stay_col in tmp.columns else ('stay_id' if 'stay_id' in tmp.columns else 'icustay_id' if 'icustay_id' in tmp.columns else None)
                        
                        if time_col is not None and merged_stay_col and merged_stay_col in tmp.columns and 'intime' in tmp.columns and len(tmp) > 0:
                            # 获取所有唯一的 stay_id 及其 intime，按 intime 排序
                            stay_info = tmp[[merged_stay_col, 'intime']].drop_duplicates().sort_values('intime')
                            
                            if len(stay_info) > 1:
                                # 有多个 stay_id，需要实现 rolling join
                                stays_list = stay_info[merged_stay_col].tolist()
                                intimes_list = stay_info['intime'].tolist()
                                
                                if DEBUG_MODE:
                                    print(f"      🔄 [Rolling Join] 检测到多个 {merged_stay_col}: {stays_list}")
                                    print(f"      🔄 [Rolling Join] 对应 intime: {intimes_list}")
                                    print(f"      🔄 [Rolling Join] 目标 {merged_stay_col}: {target_stay_ids}")
                                
                                # 为每个 stay 计算其有效时间范围
                                # stay_i 的有效范围是: [prev_stay_outtime, next_stay_intime)
                                # 但使用 roll = -Inf 意味着：data_time < next_stay_intime
                                
                                result_frames = []
                                for i, (stay_id, intime) in enumerate(zip(stays_list, intimes_list)):
                                    # 只处理用户请求的 stay_id
                                    if target_stay_ids and stay_id not in target_stay_ids:
                                        continue
                                    
                                    # 过滤属于当前 stay_id 的行
                                    stay_mask = tmp[merged_stay_col] == stay_id
                                    
                                    if i < len(stays_list) - 1:
                                        # 不是最后一个 stay，数据时间必须小于下一个 stay 的 intime
                                        next_intime = intimes_list[i + 1]
                                        time_mask = tmp[time_col] < next_intime
                                        stay_data = tmp[stay_mask & time_mask].copy()
                                        if DEBUG_MODE:
                                            print(f"      🔄 [Rolling Join] {merged_stay_col}={stay_id}: time < {next_intime}, 保留 {len(stay_data)} 行")
                                    else:
                                        # 最后一个 stay，没有时间上限
                                        stay_data = tmp[stay_mask].copy()
                                        if DEBUG_MODE:
                                            print(f"      🔄 [Rolling Join] {merged_stay_col}={stay_id}: 最后一个stay, 保留 {len(stay_data)} 行")
                                    
                                    result_frames.append(stay_data)
                                
                                if result_frames:
                                    tmp = pd.concat(result_frames, ignore_index=True)
                                    if DEBUG_MODE:
                                        print(f"      🔄 [Rolling Join] 多 {merged_stay_col} 时间过滤完成: {len(tmp)} 行")
                        
                        # 确保只保留用户请求的 stay_id/icustay_id（防止遗漏过滤）
                        if target_stay_ids and merged_stay_col and merged_stay_col in tmp.columns:
                            before_filter = len(tmp)
                            tmp = tmp[tmp[merged_stay_col].isin(target_stay_ids)]
                            if DEBUG_MODE and len(tmp) != before_filter:
                                print(f"      🎯 [最终过滤] 只保留目标 {merged_stay_col}: {before_filter} → {len(tmp)} 行")

                        # CRITICAL FIX: Use ICU outtime as upper bound
                        # ricu.R uses ICU discharge (outtime) as the time window, NOT hospital discharge
                        # See ricu/R/data-utils.R: id_win_helper.miiv_env uses icustay's intime/outtime
                        before_filter = len(tmp)

                        # Debug output for ICU window filter
                        if DEBUG_MODE:
                            print(f"      🏥 [ICU窗口] 开始处理: 表={source.table}, 行数={len(tmp)}")
                            if 'outtime' in tmp.columns:
                                print(f"      🏥 [ICU窗口] tmp包含outtime: {tmp['outtime'].notna().sum()}个有效值")
                            else:
                                print("      🏥 [ICU窗口] ❌ tmp不包含outtime列!")

                        # Use ICU outtime for filtering (ricu.R behavior)
                        # Data points after ICU discharge should be excluded
                        if 'outtime' in tmp.columns:
                            mask_time = tmp['outtime'].isna() | (tmp[time_col] <= tmp['outtime'])
                            tmp = tmp[mask_time].copy()
                            filter_type = "ICU出院窗口"
                        else:
                            filter_type = "无时间过滤(缺少outtime)"

                        after_filter = len(tmp)
                        # 只在调试模式下打印时间过滤信息
                        if DEBUG_MODE and before_filter > after_filter:
                            print(f"      ⏱️  [{concept_name}] ricu.R-style时间过滤 ({filter_type}): {source.table} 从 {before_filter} 行 → {after_filter} 行")
                        
                        # CRITICAL FIX: 无论tmp是否为空，都要更新frame
                        # 如果tmp为空（没有匹配的数据或被时间过滤），frame也应该为空
                        if not tmp.empty:
                            # Preserve exact source endpoints on the ICU clock before
                            # callbacks; only hourly materialization may round them.
                            if 'intime' in tmp.columns and tmp['intime'].notna().any():
                                # Convert all datetime time columns to relative hours
                                datetime_cols = []
                                for col in tmp.columns:
                                    if col in ['starttime', 'endtime', 'charttime', 'storetime', 'startdate', 'enddate'] and col != 'intime':
                                        if pd.api.types.is_datetime64_any_dtype(tmp[col]):
                                            datetime_cols.append(col)
                                
                                if datetime_cols:
                                    for col in datetime_cols:
                                        relative_td = tmp[col] - tmp['intime']
                                        relative_mins = relative_td.dt.total_seconds() / 60.0
                                        tmp[col] = relative_mins / 60.0
                                    if DEBUG_MODE:
                                        print(f"      🕐 [时间转换] {datetime_cols} 从 datetime → 精确相对小时数")
                            
                            # 将过滤后的数据作为新frame，仅保留必要列
                            drop_cols = [c for c in ['intime', 'outtime'] if c in tmp.columns]
                            frame = tmp.drop(columns=drop_cols)
                            if DEBUG_MODE: print(f"   ✅ [{concept_name}] MIMIC {source.table}: 合并+过滤后 {len(frame)} 行")
                        else:
                            # tmp为空的原因可能是：1) 没有匹配的住院数据，2) 时间过滤后为空
                            # 这是正常的数据过滤行为（例如实验室结果在ICU出院后采集，或在miiv中是ICU入院前的数据）
                            if DEBUG_MODE:
                                reason = "ricu.R-style时间过滤" if before_filter > 0 else "ICU住院匹配"
                                logger.warning(f"[{concept_name}] MIMIC {source.table}: {reason}empty after filtering (raw {len(frame)} rows -> matched {before_filter} rows -> 0 rows after filtering)")
                            frame = pd.DataFrame(columns=frame.columns)
                            
                        # 🔗 关键修复：如果用户提供了特定的 stay_id/icustay_id，在映射后再次过滤
                        # 确保只返回用户指定的 stay 的数据
                        final_stay_col = merged_stay_col if merged_stay_col and merged_stay_col in frame.columns else None
                        if final_stay_col and patient_ids:
                            # 使用之前保存的current_expanded_patient_ids
                            if current_expanded_patient_ids and isinstance(current_expanded_patient_ids, dict):
                                # 尝试获取 stay_id 或 icustay_id
                                specified_stay_ids = current_expanded_patient_ids.get(final_stay_col) or current_expanded_patient_ids.get('stay_id') or current_expanded_patient_ids.get('icustay_id')
                                if specified_stay_ids:
                                    before_stay_filter = len(frame)
                                    frame = frame[frame[final_stay_col].isin(specified_stay_ids)].copy()
                                    if DEBUG_MODE and before_stay_filter > len(frame):
                                        print(f"      🔍 [{concept_name}] {final_stay_col}过滤: {before_stay_filter}行 → {len(frame)}行 (保留{len(specified_stay_ids)}个{final_stay_col})")
                        
                        if defaults.id_var == 'subject_id' and final_stay_col and final_stay_col in frame.columns:
                                id_columns = [final_stay_col]
                                if DEBUG_MODE: print(f"   🔄 MIMIC特殊处理: {source.table} ID列从 subject_id → {final_stay_col} (行数: {len(frame)})")
                    else:
                        # 没有明确时间列，退化为subject级合并（可能产生冗余），但仍补充stay_id/icustay_id
                        merge_cols = ['subject_id']
                        if actual_stay_col in icu_df.columns:
                            merge_cols.append(actual_stay_col)
                            frame = frame.merge(icu_df[merge_cols], on='subject_id', how='inner')
                            if defaults.id_var == 'subject_id':
                                id_columns = [actual_stay_col]
                                if DEBUG_MODE: print(f"   🔄 MIMIC特殊处理(无时间列): {source.table} ID列从 subject_id → {actual_stay_col} (行数: {len(frame)})")
                except StorageIntegrityError:
                    raise
                except Exception as ex:
                    logger.warning(f"Failed to time-map labevents to icu stays: {ex}")
                    if verbose:
                        import traceback
                        traceback.print_exc()
                    # 失败时不做强制映射，保持原逻辑
            
            # MIMIC-IV特殊处理：admissions表只有subject_id和hadm_id，需要映射到stay_id
            if source.table == 'admissions' and 'subject_id' in frame.columns and 'stay_id' not in frame.columns:
                if DEBUG_MODE: print("   ➡️  进入 MIMIC-IV admissions特殊处理")
                try:
                    # 加载icustays获取subject_id→hadm_id→stay_id映射
                    icustay_filters = []
                    current_expanded_patient_ids = None
                    if patient_ids:
                        current_expanded_patient_ids = self._expand_patient_ids(
                            patient_ids, 
                            'subject_id',
                            data_source,
                            verbose=False
                        )
                        subj_vals = current_expanded_patient_ids.get('subject_id') if isinstance(current_expanded_patient_ids, dict) else current_expanded_patient_ids
                        if subj_vals:
                            icustay_filters.append(
                                FilterSpec(column='subject_id', op=FilterOp.IN, value=subj_vals)
                            )
                    
                    icustays = data_source.load_table('icustays', filters=icustay_filters if icustay_filters else None, verbose=verbose)
                    
                    # 🔧 FIX 2026-02: 支持 MIMIC-III (icustay_id) 和 MIMIC-IV (stay_id)
                    db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                    target_id_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
                    icu_cols = ['subject_id', 'hadm_id', target_id_col, 'intime']
                    icu_cols = [c for c in icu_cols if c in (icustays.data.columns if hasattr(icustays, 'data') else icustays.columns)]
                    
                    if hasattr(icustays, 'data'):
                        icu_df = icustays.data[icu_cols].drop_duplicates()
                    else:
                        icu_df = icustays[icu_cols].drop_duplicates()
                    
                    # 重命名为统一的 stay_id 以便后续代码使用
                    if target_id_col != 'stay_id' and target_id_col in icu_df.columns:
                        icu_df = icu_df.rename(columns={target_id_col: 'stay_id'})
                    
                    # 🔧 FIX: 实现 ricu 的 rolling join 逻辑用于 death 概念
                    # 当同一个 hadm_id 有多个 ICU stay 时，death 应该分配给最近的 stay
                    # ricu 使用 roll = -Inf (向前滚动): 找第一个 intime >= data_time 的 stay
                    # 如果没有找到，分配给最后一个 stay
                    
                    # 通过hadm_id映射到stay_id（admissions是hospital级别，icustays是ICU级别）
                    if 'hadm_id' in frame.columns and 'hadm_id' in icu_df.columns:
                        before_merge = len(frame)
                        
                        # 获取用户请求的 stay_id 列表（用于最终过滤）
                        specified_stay_ids = None
                        if patient_ids and current_expanded_patient_ids and isinstance(current_expanded_patient_ids, dict) and 'stay_id' in current_expanded_patient_ids:
                            specified_stay_ids = set(current_expanded_patient_ids['stay_id'])
                        
                        # 🚀 性能优化：使用向量化操作替代逐行循环
                        # 检查是否需要 rolling join（同一 hadm_id 有多个 stay）
                        stays_per_hadm = icu_df.groupby('hadm_id')['stay_id'].count()
                        multi_stay_hadms = set(stays_per_hadm[stays_per_hadm > 1].index.tolist())
                        single_stay_hadms = set(stays_per_hadm[stays_per_hadm == 1].index.tolist())
                        
                        # 获取时间列: 使用 source.index_var（配置中的 index_var，如 deathtime）
                        time_col_for_rolling = source.index_var
                        
                        # 🚀 优化策略：
                        # 1. 单 stay 的 hadm_id 使用向量化 merge（大多数情况）
                        # 2. 多 stay 的 hadm_id 使用 merge_asof 进行 rolling join
                        
                        result_frames = []
                        
                        # 步骤1: 处理单 stay 的 hadm_id（向量化 merge，非常快）
                        single_stay_mask = frame['hadm_id'].isin(single_stay_hadms)
                        if single_stay_mask.any():
                            single_stay_frame = frame[single_stay_mask].copy()
                            single_stay_icu = icu_df[icu_df['hadm_id'].isin(single_stay_hadms)][['hadm_id', 'stay_id']]
                            merged_single = single_stay_frame.merge(single_stay_icu, on='hadm_id', how='inner')
                            if not merged_single.empty:
                                result_frames.append(merged_single)
                        
                        # 步骤2: 处理多 stay 的 hadm_id（使用 merge_asof 或简化逻辑）
                        if multi_stay_hadms and time_col_for_rolling and time_col_for_rolling in frame.columns:
                            multi_stay_mask = frame['hadm_id'].isin(multi_stay_hadms)
                            if multi_stay_mask.any():
                                multi_stay_frame = frame[multi_stay_mask].copy()
                                multi_stay_icu = icu_df[icu_df['hadm_id'].isin(multi_stay_hadms)].copy()
                                
                                # 确保时间列是 datetime 类型
                                multi_stay_frame[time_col_for_rolling] = pd.to_datetime(multi_stay_frame[time_col_for_rolling], errors='coerce')
                                multi_stay_icu['intime'] = pd.to_datetime(multi_stay_icu['intime'], errors='coerce')
                                
                                # 过滤掉无效时间
                                valid_time_mask = multi_stay_frame[time_col_for_rolling].notna()
                                multi_stay_frame = multi_stay_frame[valid_time_mask].copy()
                                
                                if not multi_stay_frame.empty:
                                    # 使用 merge_asof 进行 rolling join（向量化操作）
                                    # 排序要求
                                    multi_stay_frame = multi_stay_frame.sort_values(time_col_for_rolling)
                                    multi_stay_icu = multi_stay_icu.sort_values('intime')
                                    
                                    # merge_asof: direction='forward' 找第一个 >= 的值
                                    # 这对应 ricu 的 roll = -Inf 行为
                                    merged_multi = pd.merge_asof(
                                        multi_stay_frame,
                                        multi_stay_icu[['hadm_id', 'stay_id', 'intime']],
                                        left_on=time_col_for_rolling,
                                        right_on='intime',
                                        by='hadm_id',
                                        direction='forward'
                                    )
                                    
                                    # 对于没有匹配到的（时间在所有 stay 之后），分配给最后一个 stay
                                    no_match = merged_multi['stay_id'].isna()
                                    if no_match.any():
                                        # 获取每个 hadm_id 的最后一个 stay
                                        last_stays = multi_stay_icu.groupby('hadm_id').last().reset_index()[['hadm_id', 'stay_id']]
                                        last_stays = last_stays.rename(columns={'stay_id': 'last_stay_id'})
                                        merged_multi = merged_multi.merge(last_stays, on='hadm_id', how='left')
                                        merged_multi.loc[no_match, 'stay_id'] = merged_multi.loc[no_match, 'last_stay_id']
                                        merged_multi = merged_multi.drop(columns=['last_stay_id'], errors='ignore')
                                    
                                    # 删除临时列
                                    merged_multi = merged_multi.drop(columns=['intime'], errors='ignore')
                                    
                                    if not merged_multi.empty:
                                        result_frames.append(merged_multi)
                        elif multi_stay_hadms:
                            # 没有时间列，对多 stay 使用第一个 stay
                            multi_stay_mask = frame['hadm_id'].isin(multi_stay_hadms)
                            if multi_stay_mask.any():
                                multi_stay_frame = frame[multi_stay_mask].copy()
                                # 获取每个 hadm_id 的第一个 stay
                                first_stays = icu_df[icu_df['hadm_id'].isin(multi_stay_hadms)].groupby('hadm_id').first().reset_index()[['hadm_id', 'stay_id']]
                                merged_multi = multi_stay_frame.merge(first_stays, on='hadm_id', how='inner')
                                if not merged_multi.empty:
                                    result_frames.append(merged_multi)
                        
                        # 合并所有结果
                        if result_frames:
                            frame = pd.concat(result_frames, ignore_index=True)
                        else:
                            frame = pd.DataFrame(columns=list(frame.columns) + ['stay_id'])
                        
                        if DEBUG_MODE:
                            print(f"      🏥 [{concept_name}] admissions→icustays映射: {before_merge}行 → {len(frame)}行")
                        
                        # 最终stay_id过滤（如果还没有在 rolling join 中过滤）
                        if specified_stay_ids and 'stay_id' in frame.columns:
                            before_stay_filter = len(frame)
                            frame = frame[frame['stay_id'].isin(specified_stay_ids)].copy()
                            if DEBUG_MODE and before_stay_filter > len(frame):
                                print(f"      🔍 [{concept_name}] stay_id过滤: {before_stay_filter}行 → {len(frame)}行")
                        
                        # 🔧 FIX 2026-02: MIMIC-III 需要将 stay_id 重命名回 icustay_id
                        if target_id_col == 'icustay_id' and 'stay_id' in frame.columns:
                            frame = frame.rename(columns={'stay_id': 'icustay_id'})
                            id_columns = ['icustay_id']
                            if DEBUG_MODE: print("   🔄 MIMIC-III特殊处理: admissions ID列从 subject_id → icustay_id")
                        elif defaults.id_var == 'subject_id' and 'stay_id' in frame.columns:
                            id_columns = ['stay_id']
                            if DEBUG_MODE: print("   🔄 MIMIC-IV特殊处理: admissions ID列从 subject_id → stay_id")
                except StorageIntegrityError:
                    raise
                except Exception as ex:
                    logger.warning(f"Failed to map admissions to icu stays: {ex}")
                    if verbose:
                        import traceback
                        traceback.print_exc()

            # 如果配置中没有ID列，尝试从数据中自动检测
            # 🔧 FIX 2026-02-05: 对于 MIMIC-III，始终优先使用 icustay_id（如果存在）
            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
            
            # 检查是否需要覆盖表配置的 id_columns
            should_detect_id = not table.id_columns
            
            # 🔧 MIMIC-III 特殊处理：labevents 配置了 hadm_id，但实际需要用 icustay_id
            if db_name in ('mimic', 'mimic_demo') and 'icustay_id' in frame.columns:
                # 如果数据中有 icustay_id，强制使用它
                should_detect_id = True
            
            if should_detect_id:
                # 检查数据中是否有常见的ID列
                # 🔧 修复: 根据数据库类型优先选择合适的ID列
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                
                # 数据库特定的ID列优先顺序
                if db_name in ['aumc']:
                    common_id_cols = ['admissionid', 'patientid']
                elif db_name in ['eicu', 'eicu_demo']:
                    common_id_cols = ['patientunitstayid', 'patientid']
                elif db_name in ['hirid']:
                    common_id_cols = ['patientid']
                elif db_name in ('mimic', 'mimic_demo'):
                    # 🔧 FIX 2026-02-05: MIMIC-III 使用 icustay_id（不是 stay_id）
                    common_id_cols = ['icustay_id', 'hadm_id', 'subject_id']
                else:
                    # MIMIC-IV 等
                    common_id_cols = ['stay_id', 'icustay_id', 'hadm_id', 'subject_id']
                
                found_id_cols = [col for col in common_id_cols if col in frame.columns]
                if found_id_cols:
                    # 使用第一个找到的ID列（已按数据库优先顺序排列）
                    preferred_id = found_id_cols[0]
                    id_columns = [preferred_id]
                    if DEBUG_MODE: print(f"   🔍 自动检测到ID列: {preferred_id} (db={db_name})")
            else:
                id_columns = id_columns or list(table.id_columns)
            
            # 每个源使用自己的 index_column 和 unit_column
            # 不要复用循环外的变量，避免多源概念时第一个源的配置覆盖后续源
            source_index_column = source.index_var or table.index_column
            source_unit_column = source.unit_var or table.unit_column
            
            # 🔧 FIX 2025-02: 只有当frame有数据时才更新全局的index_column
            # 问题：多源概念中，第一个源（DuckDB聚合）可能返回0行但设置了index_column='measuredat_minutes'
            # 第二个源（callback）返回有效数据，时间列是'measuredat'
            # 如果总是用第一个源的index_column，合并后数据会因为该列全是NaN而被丢弃
            # 解决：只有当源返回非空数据时，才更新全局index_column
            if not index_column and len(frame) > 0:
                index_column = source_index_column
            elif (
                empty_source_index_column is None
                and len(frame) == 0
                and getattr(table, '_pre_aggregated', False)
            ):
                # Only a DuckDB-aggregated frame already names the canonical
                # time axis; a raw frame's native column is renamed later.
                empty_source_index_column = next(
                    (
                        column
                        for column in (table.index_column, source_index_column)
                        if column and column in frame.columns
                    ),
                    None,
                )
            if not unit_column and len(frame) > 0:
                unit_column = source_unit_column

            time_columns = list(
                {
                    *time_columns,
                    *(table.time_columns or []),
                    *( [source_index_column] if source_index_column else []),
                }
            )

            # 处理 dur_var：如果指定了 dur_var="endtime"，计算 duration = endtime - starttime
            # 参考 R ricu load_win.R 中的 dur_is_end 逻辑:
            # if (dur_is_end) {
            #   res <- res[, c(dur_var) := get(dur_var) - get(index_var)]
            # }
            # 🔧 CRITICAL FIX 2025-02-14: R ricu uses 'dur_var' as the column name, not 'concept_name_dur'
            # And the value is in MINUTES for MIIV (not timedelta or hours)
            if source.dur_var and source.dur_var in frame.columns:
                if source_index_column and source_index_column in frame.columns:
                    # R ricu always uses 'dur_var' as the output column name
                    duration_col = 'dur_var'
                    dur_is_end = False  # 是否需要计算 duration = endtime - starttime
                    
                    # Case 1: datetime 类型的 endtime
                    if pd.api.types.is_datetime64_any_dtype(frame[source.dur_var]):
                        dur_is_end = True
                        # 确保 starttime 也是 datetime
                        if not pd.api.types.is_datetime64_any_dtype(frame[source_index_column]):
                            frame[source_index_column] = pd.to_datetime(frame[source_index_column], errors='coerce')
                        
                        # 计算 duration (timedelta) 然后转为分钟（匹配 R ricu）
                        frame[duration_col] = (frame[source.dur_var] - frame[source_index_column]).dt.total_seconds() / 60
                    
                    # Case 2: 数值类型的 endtime (如 AUMC 的毫秒时间)
                    # 结束时间语义来自字典契约/列名，不从当前患者批次抽样猜测。
                    elif pd.api.types.is_numeric_dtype(frame[source.dur_var]) and \
                         pd.api.types.is_numeric_dtype(frame[source_index_column]):
                        if _source_duration_is_end(source):
                            dur_is_end = True
                            # 计算 duration = endtime - starttime (数值)
                            # 🔧 FIX 2025-02-14: R ricu keeps duration in MINUTES, NOT hours
                            # AUMC: 分钟（datasource.py 已将 ms 转为分钟）
                            # eICU: 分钟（offset 列本身就是分钟）
                            frame[duration_col] = (
                                frame[source.dur_var]
                                - frame[source_index_column]
                            )

                            if DEBUG_MODE:
                                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                                print(
                                    f"   🔧 {db_name} dur_is_end=True: "
                                    f"{source.dur_var}="
                                    f"{frame[source.dur_var].head(3).tolist()}, "
                                    f"{source_index_column}="
                                    f"{frame[source_index_column].head(3).tolist()}"
                                )
                    
                    if dur_is_end and DEBUG_MODE:
                        print(f"   dur_var '{source.dur_var}' → duration '{duration_col}' (示例: {frame[duration_col].head(1).tolist()})")
                    if dur_is_end:
                        from ..table.duration import (
                            UNIT_MINUTES,
                            UNIT_SECONDS,
                            set_dur_var_unit,
                        )

                        frame = _drop_negative_source_end_durations(
                            frame,
                            concept_name=concept_name,
                            source_table=source.table,
                            column=duration_col,
                        )
                        source_db = (
                            data_source.config.name
                            if hasattr(data_source, "config")
                            and hasattr(data_source.config, "name")
                            else ""
                        )
                        # SIC Offset/OffsetEnd are seconds.  Every other
                        # numeric end-offset producer reaching this point is
                        # normalised to minutes by its source loader.
                        set_dur_var_unit(
                            frame,
                            UNIT_SECONDS
                            if source_db in {"sic", "sic_demo"}
                            else UNIT_MINUTES,
                        )
                if "dur_var" in frame.columns and pd.api.types.is_numeric_dtype(
                    frame["dur_var"]
                ):
                    from ..table.duration import (
                        UNIT_MINUTES,
                        get_dur_var_unit,
                        set_dur_var_unit,
                    )

                    # Source-level end offsets are normalized to numeric
                    # minutes by the loader even when the original end-time
                    # column arrives as an object/string. Declare that exact
                    # producer contract before value-only callbacks project
                    # the frame.
                    if not get_dur_var_unit(frame):
                        set_dur_var_unit(frame, UNIT_MINUTES)

            value_column = source.value_var or table.value_column
            if value_column is None:
                raise ValueError(
                    f"Concept '{concept_name}' has no value column in table "
                    f"'{source.table}'. Provide 'value_var' in the dictionary."
                )

            # 检查是否有 apply_map(var='sub_var') 回调
            # 这种情况下，应该使用映射后的 sub_var 作为最终的值列
            uses_sub_var_mapping = False
            if source.callback and 'apply_map' in source.callback and 'var' in source.callback:
                # 匹配 apply_map(..., var='sub_var') 或 apply_map(..., var="sub_var")
                match = re.search(r"var\s*=\s*['\"]sub_var['\"]", source.callback)
                if match and source.sub_var:
                    uses_sub_var_mapping = True

            # 如果value_column不在frame中，可能需要先创建（例如从callback创建）
            # 先检查value_column是否存在，如果不存在，可能需要通过callback创建
            if DEBUG_MODE:
                print(f"   🔎 重命名前: value_column={value_column}, 在frame中={value_column in frame.columns}, frame行数={len(frame)}")
            
            # 标记回调是否已被应用，避免重复调用
            # 🚀 如果 convert_unit 已在 DuckDB 后置处理中应用，标记为已完成
            callback_applied = _convert_unit_callback_for_duckdb or family_c_gap
            
            if value_column not in frame.columns:
                # 对于某些概念（如lgl_cncpt），value_column可能通过callback创建
                # 先尝试应用callback，然后再检查
                frame = _apply_callback(
                    frame,
                    source,
                    concept_name,
                    unit_column,
                    resolver=self,
                    patient_ids=patient_ids,
                    data_source=data_source,
                    interval=interval, _capture_dose_spans=True,
                )
                callback_applied = True  # 标记回调已应用
                # 如果callback创建了concept_name，更新value_column
                if concept_name in frame.columns:
                    value_column = concept_name
                elif value_column not in frame.columns:
                    # 如果仍然不存在，跳过这个源
                    if DEBUG_MODE:
                        logger.warning(f"value_column '{value_column}' does not exist; skipping this source")
                    frame = pd.DataFrame()
                    continue

            rename_map = {value_column: concept_name}
            frame = frame.rename(columns=rename_map)
            
            if DEBUG_MODE:
                print(f"   🔄 重命名后: concept_name={concept_name}, 在frame中={concept_name in frame.columns}, frame行数={len(frame)}")

            # If unit_column is specified but not in frame, set to None
            # This can happen if callbacks don't preserve unit columns
            if unit_column and unit_column not in frame.columns:
                unit_column = None

            # A regex-only rgx_itm may already have been resolved to exact
            # sub_var values above and pushed down into the parquet query.
            # Re-applying the regex here is both redundant and incorrect after
            # DuckDB aggregation: sub_var is no longer present and the value
            # column has been renamed to concept_name, so numeric measurements
            # (for example eICU ETCO2) would be matched against the label regex
            # and every row would be discarded.
            if source.regex and _rgx_pre_matched_ids is None:
                # 确定 regex 应该应用在哪一列：
                # - 如果同时存在 ids 和 regex，ids 用于过滤 sub_var，regex 用于过滤 value_var
                # - 如果只有 regex（没有 ids），regex 用于过滤 sub_var（ricu 的 rgx_itm 行为）
                # 注意：此时 value_var 可能已被重命名为 concept_name，需要检查两者
                if source.ids is not None and source.value_var:
                    # 混合模式：ids 过滤 sub_var，regex 过滤 value_var
                    # 但 value_var 可能已被重命名为 concept_name
                    if source.value_var in frame.columns:
                        regex_column = source.value_var
                    elif concept_name in frame.columns:
                        # value_var 已被重命名为 concept_name
                        regex_column = concept_name
                    else:
                        regex_column = source.value_var  # 会在下面触发跳过
                else:
                    # 标准 rgx_itm 模式：regex 过滤 sub_var
                    # 🔧 FIX: 如果 sub_var == value_var，则 sub_var 已被重命名为 concept_name
                    # 需要使用 concept_name 而不是 sub_var
                    if source.sub_var == source.value_var:
                        regex_column = concept_name
                    elif source.sub_var in frame.columns:
                        regex_column = source.sub_var
                    else:
                        # sub_var 可能被重命名了，尝试 concept_name
                        regex_column = concept_name if concept_name in frame.columns else source.sub_var
                
                if not regex_column:
                    raise ValueError(
                        f"Concept '{concept_name}' specifies a regex but no column to match against."
                    )
                if regex_column not in frame.columns:
                    # 如果目标列不存在，跳过这个源
                    if DEBUG_MODE:
                        logger.warning(f"regex column '{regex_column}' does not exist; skipping this source")
                    frame = pd.DataFrame()
                    continue
                # 使用 regex=True 并抑制 UserWarning
                # str.contains 会警告如果正则表达式有捕获组但没有使用 str.extract
                # 这里我们只需要匹配，不需要提取，所以抑制这个警告
                pattern = source.regex
                series = frame[regex_column].astype(str)
                before_regex = len(frame)
                # 使用 regex=True, na=False, 并抑制捕获组警告
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', 
                                          message='This pattern is interpreted as a regular expression',
                                          category=UserWarning)
                    frame = frame[series.str.contains(pattern, case=False, na=False, regex=True)]
                if DEBUG_MODE:
                    print(f"   ✓ regex 过滤 (列={regex_column}, pattern='{pattern}'): {before_regex} → {len(frame)} 行")

            # ⚠️ CRITICAL FIX: 必须先应用回调函数（如 convert_unit）再应用值范围过滤和单位过滤
            # 原因：temp 等概念可能需要先将华氏度转换为摄氏度，然后再过滤 32-42°C 的范围和 C/°C 单位
            # 如果先过滤，华氏度值（97-100°F）和单位（°F）会因为不符合要求而被误删
            
            # 应用回调（在值范围过滤和单位过滤之前）
            # 只有当回调尚未被应用时才调用（避免重复调用导致duration变为0的问题）
            if not callback_applied:
                frame = _apply_callback(
                    frame,
                    source,
                    concept_name,
                    source_unit_column,
                    resolver=self,
                    patient_ids=patient_ids,
                    data_source=data_source,
                    interval=interval, _capture_dose_spans=True,
                )
            from .aumc_intervals import expand_source_windows

            frame = expand_source_windows(
                frame, source, concept_name, source_index_column, data_source, interval,
            )
            from ..table.duration import get_dur_var_unit

            # Keep the declaration outside DataFrame.attrs as the remaining
            # source pipeline may merge admission times or filter rows. Those
            # pandas operations are allowed to discard attrs even though they
            # do not alter ``dur_var``.
            source_dur_unit = get_dur_var_unit(frame)

            # 🔧 FIX: After callback, if source_index_column was consumed/renamed by
            # the callback (e.g. sic_death renames OffsetOfDeath→death and adds charttime),
            # update source_index_column to the new time column so it appears in ordered_cols.
            if (source_index_column and
                    source_index_column not in frame.columns and
                    len(frame) > 0):
                consumed_source_index = source_index_column
                for fallback_time in ['charttime', 'starttime', 'datetime']:
                    if fallback_time in frame.columns:
                        source_index_column = fallback_time
                        if index_column == consumed_source_index:
                            index_column = fallback_time
                        break
            
            # 单位过滤（在回调之后）
            if definition.units and source_unit_column and source_unit_column in frame.columns:
                allowed_units = {unit.lower() for unit in definition.units}
                
                # 单位归一化：处理等价单位
                # 例如 '10^9/l' 等价于 'G/l' (Giga = 10^9)
                # 🔧 mcL 和 uL 是等价单位：micro-Liter
                unit_equivalents = {
                    '10^9/l': 'g/l',
                    '10^9/L': 'g/l',
                    '10e9/l': 'g/l',
                    'K/ul': 'k/ul',  # 大小写归一化
                    'K/mcL': 'k/ul',  # eICU uses mcL instead of uL (microliter)
                    'k/mcl': 'k/ul',  # eICU uses mcL instead of uL (microliter)
                    '10^3/mcL': '10(3)/mcl',  # Alternative notation
                    '10^3/uL': '10(3)/mcl',   # Alternative notation
                    # eICU 单位归一化
                    'Units/L': 'iu/l',  # eICU uses 'Units/L' for enzyme activities (ALP, ALT, AST, etc.)
                    'units/l': 'iu/l',  # eICU uses 'Units/L' for enzyme activities
                    'U/L': 'iu/l',      # Common alternative
                    'u/l': 'iu/l',      # Common alternative (lowercase)
                    # AUMC 荷兰语单位
                    'ie': 'units',  # Internationale Eenheden (国际单位)
                    'ie/uur': 'units/hr',  # 单位/小时
                    'iu': 'units',  # International Units
                    'iu/hr': 'units/hr',
                }
                
                # 🔧 CRITICAL: 与 R ricu 保持一致，只报告单位警告，不过滤数据
                # R ricu 的 report_set_unit() 函数只打印警告消息:
                #   "not all units are in [expected]: actual_units"
                # 它不会删除数据，只是记录警告信息
                # 
                # 之前的实现对非 AUMC 数据库应用严格单位过滤，但这会导致:
                # - MIMIC-III resp 概念丢失 itemid 618/619 数据（使用 BPM 单位而非 insp/min）
                # - 其他单位变体的数据丢失
                # 
                # 为与 R ricu 完全一致，现在对所有数据库都只报告警告，不过滤
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                if concept_name == 'fio2' and db_name == 'aumc':
                    # AmsterdamUMCdb labels FiO2 percentage channels as
                    # "Geen"/"None" in numericitems.unit. The values are
                    # percent-scaled and bounded by the concept definition.
                    allowed_units.update({'geen', 'none'})
                if (
                    concept_name == 'fio2'
                    and db_name in {'mimic', 'mimic_demo'}
                    and getattr(source, 'table', None) == 'chartevents'
                ):
                    # MIMIC-III CareVue FiO2 channels 189/190 are labelled
                    # with VALUEUOM="torr" despite carrying fractional FiO2
                    # values (0.21-1.00). Other CareVue FiO2 rows use decFrc.
                    # Values are normalized by percent_as_numeric and bounded
                    # by the concept definition.
                    allowed_units.update({'torr', 'decfrc'})
                
                # 🔧 只报告警告，不过滤数据（与 R ricu 一致）
                unique_units = frame[source_unit_column].unique()
                unique_units_str = {str(u).strip().lower() for u in unique_units if pd.notna(u)}
                mismatched = unique_units_str - allowed_units
                if mismatched and (DEBUG_MODE or len(frame) > 0):
                    # 只在调试模式或有数据时记录
                    if DEBUG_MODE:
                        logger.warning(f"Unit warning (allowed{definition.units}): found mismatching units {mismatched}")
                    # Emit a Python warning for the log
                    import warnings
                    warnings.warn(
                        f"Concept '{concept_name}': not all units are in the allowed list {definition.units}, "
                        f"found: {mismatched}",
                        UserWarning
                    )

            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
            if (
                db_name in ['mimic', 'mimic_demo']
                and not preserve_source_clock
                and source_index_column
                and source_index_column in frame.columns
                and pd.api.types.is_datetime64_any_dtype(frame[source_index_column])
                and 'icustay_id' in frame.columns
                and len(frame) > 0
            ):
                try:
                    icustays_table = data_source.load_table(
                        'icustays',
                        columns=['icustay_id', 'intime'],
                        verbose=False,
                    )
                    icustays_df = icustays_table.data if hasattr(icustays_table, 'data') else icustays_table
                    if 'intime' in icustays_df.columns:
                        intime_map = icustays_df[['icustay_id', 'intime']].drop_duplicates().copy()
                        intime_map['intime'] = pd.to_datetime(intime_map['intime'], errors='coerce')
                        if intime_map['intime'].dt.tz is not None:
                            intime_map['intime'] = intime_map['intime'].dt.tz_localize(None)

                        frame = frame.merge(intime_map, on='icustay_id', how='left')
                        clock, lag = source_index_column, "_urine_availability_lag_h"
                        time_values = pd.to_datetime(frame[clock], errors="coerce")
                        if hasattr(time_values.dt, 'tz') and time_values.dt.tz is not None:
                            time_values = time_values.dt.tz_localize(None)
                        elapsed = time_values - frame["intime"]
                        if native_mimic_urine:
                            frame[clock] = elapsed.astype("timedelta64[ns]")
                        else:
                            rel_seconds = elapsed.dt.total_seconds()
                            frame[clock] = (
                                rel_seconds / 3600.0
                                if native_mimic_sampling
                                else np.floor(rel_seconds / 60.0) / 60.0
                            )
                        if not native_mimic_urine and lag in frame:
                            # Minute clock for values (ricu; the source stamps are whole
                            # minutes), but availability may not precede the source record:
                            # the lag keeps the sub-minute ICU intime remainder (R7-F005).
                            remainder = rel_seconds / 3600.0 - frame[clock]
                            frame[lag] = frame[lag] + remainder.fillna(0.0).to_numpy()
                        frame = frame.drop(columns=['intime'], errors='ignore')
                except StorageIntegrityError:
                    raise
                except Exception as e:
                    if DEBUG_MODE:
                        logger.warning(f"[MIMIC-III] source-level time normalisation failed: {e}")
                
                # 🔧 以下是被禁用的严格过滤逻辑（保留作为参考）
                skip_unit_filter = True  # 与 R ricu 一致，不过滤数据
                
                if not skip_unit_filter:
                    # 非 AUMC 数据库：应用严格单位过滤
                    # 🚀 快速路径：先检查唯一值，如果所有唯一值都在允许列表中，跳过昂贵的字符串操作
                    unique_units = frame[source_unit_column].unique()
                    # 转换为小写字符串集合
                    unique_units_lower = {str(u).strip().lower() for u in unique_units if pd.notna(u)}
                    
                    # 检查是否所有唯一单位都在允许列表中
                    if unique_units_lower.issubset(allowed_units):
                        # 快速路径：所有单位都匹配，无需逐行处理
                        if DEBUG_MODE:
                            print(f"   ⚡ 快速单位过滤: 所有 {len(unique_units)} 个唯一值都在允许列表中")
                    else:
                        # 慢速路径：需要逐行处理
                        # 归一化数据中的单位
                        series = frame[source_unit_column].astype(str).str.strip()
                        normalized_series = series.replace(unit_equivalents).str.lower()
                
                        # 🔧 进一步归一化：去除非字母数字字符后比较
                        # 这处理了 mmHg 的各种变体：mm Hg, mm/Hg, mm(hg), mm[Hg] 等
                        # 🚀 性能优化: 使用向量化 .str.replace() 而非 .apply() + re.sub()
                        # 原代码对 875万行数据逐行调用正则表达式，耗时 18 秒
                        # 优化后使用 pandas 内置的向量化字符串操作，快 10 倍以上
                        def normalize_unit_for_comparison(unit_str):
                            """归一化单位字符串，仅保留字母数字字符（用于小集合）"""
                            if not unit_str or pd.isna(unit_str) or unit_str in ['', 'none', 'None', 'nan']:
                                return ''
                            return re.sub(r'[^a-z0-9]', '', str(unit_str).lower())
                        
                        normalized_allowed = {normalize_unit_for_comparison(u) for u in definition.units}
                        # 🚀 向量化归一化：替换非字母数字字符为空
                        normalized_data = normalized_series.str.replace(r'[^a-z0-9]', '', regex=True)

                        # 处理None/空字符串单位的情况
                        # 对于FiO2等数据，valueuom=None时应该保留数据，而不是过滤掉
                        # 将'none'和空字符串视为匹配任何单位
                        # 🔧 FIX: 添加 'geen' (荷兰语 "无") 和其他无单位标记的支持
                        # AUMC 数据使用 'Geen' 表示无单位（如 sao2 的 0.xx 格式值）
                        no_unit_markers = {'', 'none', 'geen', 'null', 'na', 'n/a', '-'}
                        mask = (
                            normalized_series.isin(allowed_units) |  # 原始比较
                            normalized_data.isin(normalized_allowed) |  # 归一化比较
                            (normalized_series.isin(no_unit_markers))  # 无单位标记
                        )

                        before_unit = len(frame)
                        frame = frame[mask]
                        if before_unit != len(frame) and DEBUG_MODE:
                            print(f"   ✓ 单位过滤 (允许{definition.units}): {before_unit} → {len(frame)} 行")
            
            # 只有在concept_name列存在时才dropna
            # 但不要过早删除，因为某些回调函数可能会处理NaN值
            # 只在明确需要时才删除NaN（例如，在应用min/max过滤之前）
            if concept_name in frame.columns:
                # 先不删除NaN，因为某些概念（如urine24）可能需要保留NaN
                # 只在值范围过滤之前删除明显无效的NaN
                # 但如果值范围已定义，可以在过滤后删除NaN
                pass  # 暂时不删除NaN，让后续处理决定

            # 🔧 FIX 2026-02-15: filter_bounds (min/max) 移到 change_interval 之后
            # R ricu 的 load_concepts.num_cncpt 流程:
            #   load_concepts(as_item(x)) [含 change_interval] -> filter_bounds -> aggregate
            # 之前错误地在 per-source 循环内执行 filter_bounds，导致先过滤再聚合
            # 现在只在此处删除 NaN，filter_bounds 延迟到 change_interval 之后执行
            
            # 删除无效的NaN
            if concept_name in frame.columns:
                # 检查是否在merge模式（通过kwargs传递）
                keep_na_rows = (kwargs.get('_keep_na_rows', False) or _is_nullable_status_source(concept_name, source)
                                or (data_source.config.name == 'hirid' and concept_name == 'mech_vent'))
                # Missing signed terms must not become a measured zero when summed.
                if not keep_na_rows or signed_sum_bounds:
                    _before_dropna = len(frame)
                    # 只在非merge模式下删除NaN（单独加载概念时）
                    frame = frame.dropna(subset=[concept_name])
                # 在merge模式下，保留NaN行以便后续合并时创建完整时间网格

            # 如果使用了 apply_map(var='sub_var')，将映射后的 sub_var 复制到 concept_name
            if uses_sub_var_mapping and source.sub_var in frame.columns:
                # sub_var 列已经被 apply_map 映射为类别值，将其复制到 concept_name 列
                # 但是要先保存原始的数值列（如果需要的话，用于后续持续时间计算）
                # 对于 mech_vent 这种概念，原始 value 列包含持续时间，需要保留
                if concept_name in frame.columns and source.value_var:
                    # 保存原始数值列为 _duration_val
                    frame['_duration_val'] = frame[concept_name]
                # 将映射后的类别值复制到 concept_name
                frame[concept_name] = frame[source.sub_var]

            # DEBUG: 在keep_cols过滤前打印
            keep_cols = {
                *(id_columns or []),
                *( [source_index_column] if source_index_column else []),
                concept_name,
            }
            # 添加实际存在的time_columns（不强制要求所有time_columns都存在）
            for tc in (time_columns or []):
                if tc in frame.columns:
                    keep_cols.add(tc)
            
            if source_unit_column and source_unit_column in frame.columns:
                keep_cols.add(source_unit_column)
            
            # 保留 _duration_val 列（如果存在），用于后续持续时间计算
            if '_duration_val' in frame.columns:
                keep_cols.add('_duration_val')
            
            # 保留 duration 列（如果存在），用于 WinTbl
            # duration列通常命名为 concept_name + '_dur'
            duration_col_name = concept_name + '_dur'
            if duration_col_name in frame.columns:
                keep_cols.add(duration_col_name)
            
            # 只检查必需的列：id_columns, index_column, concept_name
            # 注意：对于多源概念，不同源可能使用不同的时间列名（如starttime vs charttime）
            # 所以对于索引列，我们只检查是否在数据中有任何时间列
            required_cols = {
                *(id_columns or []),
                concept_name,
            }
            missing = required_cols - set(frame.columns)
            
            # 对于索引列，检查是否在数据中有任何时间列
            if source_index_column:
                # 检查是否有source_index_column，或者有类似的时间列
                time_aliases = {"starttime", "endtime", "charttime", "storetime", "startdate", "enddate"}
                time_cols = []
                for col in frame.columns:
                    if not isinstance(col, str):
                        continue
                    lowered = col.lower()
                    if "time" in lowered or "date" in lowered or lowered in time_aliases:
                        time_cols.append(col)
                if source_index_column not in frame.columns and not time_cols:
                    missing.add(source_index_column)
            
            if missing:
                # 对于labevents等表，如果缺少stay_id但映射过程已处理，应该已经有stay_id了
                # 如果还是没有，说明映射失败，跳过这个源并继续（不报错）
                if 'stay_id' in missing and source.table in ['labevents', 'microbiologyevents']:
                    frame = pd.DataFrame()
                    continue
                # 对于eICU的infusiondrug表，patientunitstayid在某些情况下可能被过滤掉
                # 这是由于eICU数据处理管道的特殊性造成的，我们应该放宽要求
                if (hasattr(data_source, 'config') and
                    hasattr(data_source.config, 'name') and
                    data_source.config.name in ['eicu', 'eicu_demo'] and
                    source.table == 'infusiondrug' and
                    missing.issubset({'patientunitstayid', 'infusiondrugid', 'volumeoffluid'})):
                    logging.debug(f"eICU infusiondrug missing ID columns {missing}, but continuing with available data")
                    missing.discard('patientunitstayid')
                    missing.discard('infusiondrugid')
                    missing.discard('volumeoffluid')

                # 对于多源概念，如果某个源缺少index_column但其他源有，这是可以接受的
                if source_index_column in missing and len(sources) > 1:
                    missing.discard(source_index_column)

                if missing:
                    raise KeyError(
                        f"Missing expected columns {sorted(missing)} in concept "
                        f"data for '{concept_name}' (table '{source.table}')"
                    )
            # 确保ID列在数据中
            available_id_cols = [col for col in id_columns if col in frame.columns]
            if not available_id_cols and id_columns:
                logging.debug(f"Configured ID column {id_columns} is not in the data; available columns: {list(frame.columns)[:10]}")
            
            ordered_cols: List[str] = []
            # 保留所有可用的ID列（不只是第一个）
            ordered_cols.extend(available_id_cols)
            if source_index_column and source_index_column not in ordered_cols:
                ordered_cols.append(source_index_column)
            extra_time = [
                col for col in time_columns if col and col not in ordered_cols
            ]
            ordered_cols.extend(extra_time)
            ordered_cols.append(concept_name)
            from .dose_rate import SPAN_COLUMNS

            ordered_cols.extend(c for c in SPAN_COLUMNS if c in frame)
            ordered_cols.extend(c for c in ('_urine_source_lag_h', '_urine_first_lag_h', '_urine_availability_lag_h', 'vent_mode_interface') if c in frame)
            if source_unit_column and source_unit_column not in ordered_cols:
                ordered_cols.append(source_unit_column)
            
            # 🔧 FIX 2025-02-14: R ricu uses 'dur_var' as the duration column name
            # Add 'dur_var' before concept_name + '_dur' for win_tbl concepts
            if 'dur_var' in frame.columns and 'dur_var' not in ordered_cols:
                ordered_cols.append('dur_var')
            
            # Legacy: 添加 duration 列（如果存在）
            duration_col_name = concept_name + '_dur'
            if duration_col_name in frame.columns and duration_col_name not in ordered_cols:
                ordered_cols.append(duration_col_name)
            
            # 🔧 FIX: 保留 grp_var 列（如 infusionid, linkorderid）用于 per-infusion LOCF
            # R ricu's expand_intervals groups by (patient, grp_var) to create intervals
            # vaso60 needs this to replicate the per-infusion LOCF + MEDIAN pipeline
            _grp_var = (
                getattr(source, 'grp_var', None)
                or (source.params.get('grp_var') if hasattr(source, 'params') and source.params else None)
            )
            if _grp_var and _grp_var in frame.columns and _grp_var not in ordered_cols:
                ordered_cols.append(_grp_var)

            # 🔧 FIX: 保留 endtime/stoptime 列用于窗口概念展开
            # mech_vent 等窗口概念需要 endtime 来进行时间展开
            # prescriptions 表使用 stoptime 作为结束时间
            # 如果有 dur_var="endtime" 的定义，endtime 列必须保留
            for endtime_candidate in ['endtime', 'end_time', 'stop', 'stoptime']:
                if endtime_candidate in frame.columns and endtime_candidate not in ordered_cols:
                    ordered_cols.append(endtime_candidate)
                    # 不要 break，保留所有存在的结束时间列
            
            ordered_cols = [col for col in ordered_cols if col in frame.columns]
            
            # DEBUG: 检查dur_var是否被保留
            if DEBUG_MODE and 'dur_var' in frame.columns:
                print(f"   🔍 DEBUG: frame有dur_var列, ordered_cols中是否有dur_var: {'dur_var' in ordered_cols}")
                print(f"   🔍 DEBUG: ordered_cols = {ordered_cols}")
            
            # Check and remove duplicate columns before appending
            frame_subset = frame.loc[:, ordered_cols]
            if frame_subset.columns.duplicated().any():
                frame_subset = frame_subset.loc[:, ~frame_subset.columns.duplicated()]
            if source_dur_unit and "dur_var" in frame_subset.columns:
                from ..table.duration import set_dur_var_unit

                set_dur_var_unit(frame_subset, source_dur_unit)
            frame_subset = _normalize_source_dur_var_hours(
                frame_subset,
                concept_name=concept_name,
                source_frame=frame,
            )
            if source.params.get("source_item_columns"):
                from .source_channel import stamp_source_item_columns

                frame_subset = stamp_source_item_columns(frame_subset, frame, source, concept_name)
            from ..concept_output_sources import SPECIMEN_STATUS_OUTPUT_COLUMNS

            for _status_column in SPECIMEN_STATUS_OUTPUT_COLUMNS.get(concept_name, ()):
                from .source_channel import stamp_specimen_status

                frame_subset = stamp_specimen_status(frame_subset, frame, source, _status_column)
            
            if _select_channels:
                from .source_channel import stamp_rank

                frame_subset = stamp_rank(frame_subset, definition, source)
            if _sql_row_bounded_sum:
                frame_subset = frame_subset.assign(**{_SQL_ROW_BOUNDED_COLUMN: True})
            frames.append(frame_subset)

        combined_dur_unit = None
        if not frames:
            # 返回空 DataFrame 而不是报错（某些概念可能在测试数据中没有数据）
            # 检查是否是因为缺少必要的表文件
            missing_tables = []
            db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else 'unknown'

            for source in sources:
                if hasattr(source, 'table'):
                    if hasattr(data_source, 'base_path') and data_source.base_path is not None:
                        table_file = data_source.base_path / f"{source.table}.parquet"
                        csv_file = data_source.base_path / f"{source.table}.csv"
                        csv_gz_file = data_source.base_path / f"{source.table}.csv.gz"

                        if not (table_file.exists() or csv_file.exists() or csv_gz_file.exists()):
                            missing_tables.append(source.table)

            if missing_tables and db_name in ['eicu', 'eicu_demo']:
                logging.debug(f"eICU test data lacks table {missing_tables}, concept '{concept_name}' is temporarily unavailable")
            else:
                # 只对某些高级治疗概念显示INFO级别信息
                advanced_concepts = ['ecmo', 'ecmo_indication', 'mech_circ_support', 'rrt']
                if concept_name in advanced_concepts:
                    logging.info(f"Concept '{concept_name}' is unavailable in the test data (advanced therapy)")
                else:
                    logging.debug(f"Concept '{concept_name}': all {len(sources)} data sources returned empty data")
            # 创建一个空的 DataFrame，包含必要的列
            # 确保有 ID 列：使用配置的 id_columns，如果没有则使用数据库的默认ID列
            if not id_columns:
                # 从数据源名称推断默认ID列
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else 'unknown'
                id_columns = _default_id_columns_for_db(db_name)
            empty_cols = list(id_columns) + ([index_column] if index_column else []) + [concept_name]
            combined = pd.DataFrame(columns=empty_cols)
        else:
            # Check for duplicate column names before concat
            for i, frame in enumerate(frames):
                if frame.columns.duplicated().any():
                    # Keep only first occurrence of duplicate columns
                    frames[i] = frame.loc[:, ~frame.columns.duplicated()]
            
            # 🔍 DEBUG: 检查每个 frame 的患者数（只在调试模式下显示）
            if DEBUG_MODE and concept_name == 'plt':
                print(f"\\n🔍 [plt合并] 准备合并 {len(frames)} 个 sources:")
                for i, frame in enumerate(frames):
                    if 'stay_id' in frame.columns:
                        print(f"  Source {i+1}: {len(frame)}行, {frame['stay_id'].nunique()}个患者, IDs={sorted(frame['stay_id'].unique())[:5]}")
                    else:
                        print(f"  Source {i+1}: {len(frame)}行, 无stay_id列")
            
            from ..table.duration import combine_dur_var_units, set_dur_var_unit

            combined_dur_unit = combine_dur_var_units(
                frames,
                column="dur_var",
            )
            combined = pd.concat(frames, ignore_index=True)
            if db_name in {"sic", "sic_demo"}:
                from .sicdb_sources import restore_source_receipts

                combined = restore_source_receipts(combined, frames)
            if combined_dur_unit:
                set_dur_var_unit(combined, combined_dur_unit)
            
            # DEBUG: 检查combined是否有dur_var
            if DEBUG_MODE and 'dur_var' in combined.columns:
                print(f"   🔍 DEBUG: combined有dur_var列, 行数={len(combined)}")

        # A bounded (numeric) concept whose sources returned no rows keeps a
        # numeric value column; an untyped empty table must not make it object.
        if (
            combined.empty
            and concept_name in combined.columns
            and combined[concept_name].dtype == object
            and (getattr(definition, 'minimum', None) is not None or getattr(definition, 'maximum', None) is not None)
        ):
            combined[concept_name] = combined[concept_name].astype('float64')
        
        # DEBUG
        # Standardize time column name for eICU BEFORE any processing
        # eICU uses different time column names (labresultoffset, observationoffset, etc.)
        # For multi-source concepts (like abx), different sources may use different offset columns
        # Rename all offset columns to 'charttime' to enable unified processing
        db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
        if db_name in ['eicu', 'eicu_demo']:
            # All possible eICU time offset columns
            eicu_time_cols = [
                'labresultoffset', 'observationoffset', 'nursingchartoffset', 
                'respiratorycharting_offset', 'intakeoutput_offset',
                'intakeoutputoffset', 'respchartoffset',
                'infusionoffset', 'drugstartoffset', 'drugstopoffset', 'drugorderoffset',
                'culturetakenoffset', 'cultureoffset',
                # 🔥 添加 respiratorycare 表的时间列
                'respcarestatusoffset', 'ventstartoffset', 'ventendoffset',
                'priorventstartoffset', 'priorventendoffset',
                # 🔥 添加 treatment 和 nursecharting 表的时间列
                'treatmentoffset', 'nursingchartentryoffset',
            ]
            
            # 🔧 CRITICAL FIX: 查找有效的时间列（非全NaN）
            # 当多个源合并时，如果第一个源是空的，index_column 可能指向一个全是 NaN 的列
            # 需要找到第一个有数据的时间列
            combined, merged = _merge_eicu_time_columns(combined, eicu_time_cols)
            if merged:
                index_column = 'charttime'  # Update index_column for subsequent processing
        
        # 🔧 CRITICAL FIX 2026-02-05: AUMC 多源时间列统一
        # 当 DuckDB 聚合路径返回 measuredat_minutes，原始加载路径返回 measuredat 时，
        # 需要统一成一个时间列 (charttime)，否则 change_interval 会丢失数据
        elif db_name == 'aumc':
            aumc_time_cols = ['measuredat_minutes', 'measuredat', 'givenat', 'start', 'starttime']
            time_cols_in_data = [col for col in combined.columns if col in aumc_time_cols]
            
            if len(time_cols_in_data) > 1:
                if DEBUG_MODE:
                    print(f"   🔧 [AUMC] 检测到多个时间列: {time_cols_in_data}, 需要统一")
                
                # 按有效数据量排序
                def count_valid_aumc(col):
                    return combined[col].notna().sum() if col in combined.columns else 0
                
                time_cols_in_data = sorted(time_cols_in_data, key=count_valid_aumc, reverse=True)
                
                # 统一时间列为 'charttime'
                # 所有时间列到达此处时都已经是分钟单位:
                # - measuredat_minutes: DuckDB聚合路径直接输出分钟
                # - measuredat: datasource层已将ms转换为分钟
                # 不需要额外的单位转换
                
                # 2. 合并所有时间列到 charttime
                combined['charttime'] = combined[time_cols_in_data[0]]
                for col in time_cols_in_data[1:]:
                    if col in combined.columns:
                        combined['charttime'] = combined['charttime'].fillna(combined[col])
                        combined = combined.drop(columns=[col])
                
                # 删除第一个时间列（如果不同于 charttime）
                if time_cols_in_data[0] != 'charttime' and time_cols_in_data[0] in combined.columns:
                    combined = combined.drop(columns=[time_cols_in_data[0]])
                
                index_column = 'charttime'
                
                if DEBUG_MODE:
                    print(f"   🔧 [AUMC] 时间列统一完成, charttime 有效值: {combined['charttime'].notna().sum()}/{len(combined)}")

        # MIMIC-IV multi-source concepts can combine charted point events
        # (``charttime``) with procedure/input windows (``starttime`` plus
        # ``endtime``).  pd.concat keeps both start columns, while the first
        # source fixes ``index_column`` to charttime.  Without coalescing,
        # procedure rows have a null start and disappear during expansion.
        elif db_name in ['miiv', 'miiv_demo']:
            miiv_start_cols = [
                col for col in ('charttime', 'starttime')
                if col in combined.columns
            ]
            if miiv_start_cols:
                if 'charttime' not in combined.columns:
                    combined = combined.rename(
                        columns={miiv_start_cols[0]: 'charttime'}
                    )
                for col in miiv_start_cols:
                    if col == 'charttime' or col not in combined.columns:
                        continue
                    combined['charttime'] = combined['charttime'].fillna(
                        combined[col]
                    )
                    combined = combined.drop(columns=[col])
                index_column = 'charttime'

                if DEBUG_MODE:
                    print(
                        "   🔧 [MIMIC-IV] 时间列统一完成, "
                        f"charttime 有效值: "
                        f"{combined['charttime'].notna().sum()}/{len(combined)}"
                    )
        
        # 🔧 CRITICAL FIX 2026-02-09: MIMIC-III 多源时间列统一
        # MIMIC-III 的 inputevents_cv 使用 charttime，inputevents_mv 使用 starttime
        # 当两个源合并时，需要将 starttime 统一到 charttime
        # 
        # 🔧 2026-02-10 扩展修复：处理类型不一致问题
        # 问题：CV 源的 charttime 是 datetime 格式，MV 源经过 distribute_amount callback 后
        #      starttime 变成了 float（相对小时数），合并后 fillna 无法正确处理
        # 解决：检测并统一时间列类型，将 datetime 转换为相对小时数（与 callback 输出一致）
        elif db_name in ['mimic', 'mimic_demo']:
            mimic_time_cols = ['charttime', 'starttime', 'storetime', 'admittime', 'startdate', 'enddate']
            time_cols_in_data = [col for col in combined.columns if col in mimic_time_cols]
            
            # Native urine uses storetime only for availability.
            if len(time_cols_in_data) > 1 and not native_mimic_urine:
                if DEBUG_MODE:
                    print(f"   🔧 [MIMIC-III] 检测到多个时间列: {time_cols_in_data}, 需要统一")
                
                # 🔧 检测时间列类型不一致的问题
                # 如果一个列是 float（callback 返回的相对时间），另一个是 datetime（原始时间）
                # 需要将 datetime 也转换为相对时间
                col_types = {}
                for col in time_cols_in_data:
                    if col in combined.columns:
                        col_dtype = combined[col].dtype
                        if pd.api.types.is_numeric_dtype(col_dtype):
                            col_types[col] = 'numeric'
                        elif pd.api.types.is_datetime64_any_dtype(col_dtype):
                            col_types[col] = 'datetime'
                        else:
                            col_types[col] = 'other'
                
                # 如果存在类型不一致，需要统一为 numeric（相对时间）
                has_numeric = 'numeric' in col_types.values()
                has_datetime = 'datetime' in col_types.values()
                
                if has_numeric and has_datetime and not preserve_source_clock:
                    if DEBUG_MODE:
                        print(f"   🔧 [MIMIC-III] 时间列类型不一致: {col_types}, 需要转换 datetime → numeric")
                    
                    # 获取 icustays 表的 intime 用于计算相对时间
                    try:
                        icustays_table = data_source.load_table('icustays', columns=['icustay_id', 'intime'], verbose=False)
                        icustays_df = icustays_table.data if hasattr(icustays_table, 'data') else icustays_table
                        
                        if 'intime' in icustays_df.columns:
                            # 确保 intime 是 datetime 类型
                            icustays_df['intime'] = pd.to_datetime(icustays_df['intime'], errors='coerce')
                            if icustays_df['intime'].dt.tz is not None:
                                icustays_df['intime'] = icustays_df['intime'].dt.tz_localize(None)
                            
                            # 合并 intime
                            if 'icustay_id' in combined.columns:
                                combined = combined.merge(
                                    icustays_df[['icustay_id', 'intime']].drop_duplicates(),
                                    on='icustay_id', how='left'
                                )
                                
                                # 转换所有 datetime 时间列为相对小时数
                                for col, ctype in col_types.items():
                                    if ctype == 'datetime' and col in combined.columns:
                                        combined[col] = pd.to_datetime(combined[col], errors='coerce')
                                        if combined[col].dt.tz is not None:
                                            combined[col] = combined[col].dt.tz_localize(None)
                                        # 计算相对小时数
                                        combined[col] = (combined[col] - combined['intime']).dt.total_seconds() / 3600.0
                                        if DEBUG_MODE:
                                            print(f"   🔧 [MIMIC-III] 已将 {col} 从 datetime 转换为相对小时数")
                                
                                # 删除临时的 intime 列
                                if 'intime' in combined.columns:
                                    combined = combined.drop(columns=['intime'])
                    except StorageIntegrityError:
                        raise
                    except Exception as e:
                        if DEBUG_MODE:
                            logger.warning(f"[MIMIC-III] datetime-to-numeric conversion failed: {e}")
                
                # 优先使用 charttime，如果不存在则创建
                if 'charttime' not in combined.columns:
                    # 按有效数据量排序，找到最佳时间列
                    def count_valid_mimic(col):
                        return combined[col].notna().sum() if col in combined.columns else 0
                    
                    time_cols_in_data = sorted(time_cols_in_data, key=count_valid_mimic, reverse=True)
                    # 将第一个（最有数据的）时间列重命名为 charttime
                    combined = combined.rename(columns={time_cols_in_data[0]: 'charttime'})
                    time_cols_in_data = time_cols_in_data[1:]
                
                # 合并其他时间列到 charttime（使用第一个非NaN值）
                for col in time_cols_in_data:
                    if col in combined.columns and col != 'charttime':
                        combined['charttime'] = combined['charttime'].fillna(combined[col])
                        combined = combined.drop(columns=[col])
                
                index_column = 'charttime'
                
                if DEBUG_MODE:
                    print(f"   🔧 [MIMIC-III] 时间列统一完成, charttime 有效值: {combined['charttime'].notna().sum()}/{len(combined)}")

            # Multi-source concat may leave charttime as object with a mix of
            # relative-hour numerics and absolute datetimes. Converting the whole
            # object column with pd.to_datetime() would reinterpret numeric hours
            # as Unix epoch timestamps, producing huge negative relative times.
            if (
                not preserve_source_clock
                and 'charttime' in combined.columns
                and combined['charttime'].dtype == 'object'
            ):
                raw_charttime = combined['charttime'].copy()
                numeric_like_mask = raw_charttime.map(
                    lambda value: (
                        isinstance(value, (int, float, np.integer, np.floating))
                        and not isinstance(value, bool)
                    ) or (
                        isinstance(value, str)
                        and value.strip() != ''
                        and pd.to_numeric(pd.Series([value]), errors='coerce').notna().iloc[0]
                    )
                )
                datetime_like_mask = raw_charttime.map(
                    lambda value: isinstance(value, (pd.Timestamp, datetime, np.datetime64))
                )

                charttime_numeric = pd.Series(np.nan, index=raw_charttime.index, dtype='float64')
                if numeric_like_mask.any():
                    charttime_numeric.loc[numeric_like_mask] = pd.to_numeric(
                        raw_charttime.loc[numeric_like_mask],
                        errors='coerce',
                    )
                combined['charttime'] = charttime_numeric

                remaining_mask = datetime_like_mask | ((~numeric_like_mask) & raw_charttime.notna())
                if remaining_mask.any():
                    raw_time = pd.to_datetime(
                        raw_charttime.loc[remaining_mask],
                        errors='coerce',
                    )
                    if raw_time.notna().any() and 'icustay_id' in combined.columns:
                        try:
                            icustays_table = data_source.load_table(
                                'icustays',
                                columns=['icustay_id', 'intime'],
                                verbose=False,
                            )
                            icustays_df = icustays_table.data if hasattr(icustays_table, 'data') else icustays_table
                            if 'intime' in icustays_df.columns:
                                icu_intime = icustays_df[['icustay_id', 'intime']].drop_duplicates().copy()
                                icu_intime['intime'] = pd.to_datetime(icu_intime['intime'], errors='coerce')
                                if icu_intime['intime'].dt.tz is not None:
                                    icu_intime['intime'] = icu_intime['intime'].dt.tz_localize(None)

                                converted = combined.loc[remaining_mask, ['icustay_id']].copy()
                                converted['charttime_abs'] = raw_time.values
                                if hasattr(converted['charttime_abs'].dt, 'tz') and converted['charttime_abs'].dt.tz is not None:
                                    converted['charttime_abs'] = converted['charttime_abs'].dt.tz_localize(None)
                                converted = converted.merge(icu_intime, on='icustay_id', how='left')
                                rel_seconds = (
                                    converted['charttime_abs'] - converted['intime']
                                ).dt.total_seconds()
                                if native_mimic_urine:
                                    combined.loc[remaining_mask, 'charttime'] = (
                                        rel_seconds / 3600.0
                                    ).to_numpy()
                                else:
                                    combined.loc[remaining_mask, 'charttime'] = (
                                        np.floor(rel_seconds / 60.0) / 60.0
                                    )
                        except StorageIntegrityError:
                            raise
                        except Exception as e:
                            if DEBUG_MODE:
                                logger.warning(f"[MIMIC-III] charttime mixed-type normalisation failed: {e}")

                combined['charttime'] = pd.to_numeric(combined['charttime'], errors='coerce') if not pd.api.types.is_numeric_dtype(combined['charttime']) else combined['charttime']

            # 🔧 Epoch-scale charttime guard (2026-07): some callback/prescription-derived
            # concepts — notably mimic 'abx' from prescriptions.startdate — arrive as float64
            # ABSOLUTE microsecond-epoch timestamps (~6.2e15) instead of ICU-relative hours,
            # slipping past the object-dtype normalization above (that block only fires for
            # dtype == 'object'). Detect epoch-scale values (|t| far larger than any plausible
            # relative-hour span) and convert them to hours-since-ICU-admission via
            # icustays.intime, matching every other concept. Already-relative values are left
            # untouched. Validated: 100% of mimic 'abx' epoch rows convert to sane ICU-range hours.
            if ('charttime' in combined.columns
                    and pd.api.types.is_numeric_dtype(combined['charttime'])
                    and 'icustay_id' in combined.columns):
                _ct = pd.to_numeric(combined['charttime'], errors='coerce')
                _epoch_mask = _ct.abs() > 1e10  # relative hours << 1e6; epoch-µs are ~1e15
                if _epoch_mask.any():
                    try:
                        icustays_table = data_source.load_table(
                            'icustays', columns=['icustay_id', 'intime'], verbose=False,
                        )
                        icustays_df = icustays_table.data if hasattr(icustays_table, 'data') else icustays_table
                        if 'intime' in icustays_df.columns:
                            icu_intime = icustays_df[['icustay_id', 'intime']].drop_duplicates().copy()
                            icu_intime['intime'] = pd.to_datetime(icu_intime['intime'], errors='coerce')
                            if icu_intime['intime'].dt.tz is not None:
                                icu_intime['intime'] = icu_intime['intime'].dt.tz_localize(None)
                            conv = combined.loc[_epoch_mask, ['icustay_id']].copy()
                            # epoch value is microseconds-since-epoch (mimic shifted dates ~2100-2200)
                            conv['abs'] = pd.to_datetime(_ct[_epoch_mask].astype('int64'), unit='us', errors='coerce')
                            conv = conv.merge(icu_intime, on='icustay_id', how='left')
                            rel_hours = (conv['abs'] - conv['intime']).dt.total_seconds() / 3600.0
                            if not native_mimic_urine:
                                rel_hours = np.floor(rel_hours)
                            combined.loc[_epoch_mask, 'charttime'] = rel_hours.values
                    except StorageIntegrityError:
                        raise
                    except Exception as e:
                        if DEBUG_MODE:
                            logger.warning(f"[MIMIC-III] epoch charttime normalisation failed: {e}")

        # 🔧 CRITICAL FIX 2026-03-10: Multi-source concat produces object dtype for value column
        # When frames from different sources (e.g., respiratorycharting + lab) are concatenated,
        # the value column may become object dtype because each frame has different extra columns.
        # This causes change_interval to use 'first' aggregation instead of 'median'/'max',
        # silently dropping higher values from one source.
        # Example: eICU fio2 - lab FiO2=28 + resp FiO2=50 at hour 30 → first(28,50)=28 instead of max(28,50)=50
        # Fix: Coerce the concept value column to numeric after concat,
        # but ONLY if most values are actually numeric strings (not legitimate strings like 'invasive').
        if concept_name in combined.columns and not combined.empty:
            if not pd.api.types.is_numeric_dtype(combined[concept_name]):
                # The dictionary, not the batch, says whether the column is
                # numeric. Sampling the first rows let the stays sharing a
                # batch choose between median and first-row aggregation (AUMC
                # vgcs: 6735 'Geïntubeerd' is text in a numeric concept).
                from ..source_bounds import record_series_coercion
                from .value_kind import (
                    ConceptValueKindUndeclared,
                    coerce_declared_values,
                    declared_value_kind,
                    implicitly_numeric,
                )

                _database = getattr(data_source.config, "name", "")
                _original = combined[concept_name]
                _converted = coerce_declared_values(
                    _original, declared_value_kind(definition, database=_database)
                )
                # Every non-null source value that does not convert is counted
                # per concept and source (B-IMPLICIT-GATE), never dropped
                # silently; a classless concept refuses it.
                if isinstance(patient_ids, dict):
                    _coerced_stays = list(next(iter(patient_ids.values()), []))
                else:
                    _coerced_stays = None if patient_ids is None else list(patient_ids)
                _non_numeric = record_series_coercion(
                    database=_database,
                    concept=concept_name,
                    table="+".join(sorted({str(getattr(src, "table", "")) for src in sources})),
                    stays=_coerced_stays,
                    original=_original,
                    converted=_converted,
                    ids=(
                        combined[id_columns[0]]
                        if id_columns and id_columns[0] in combined.columns else None
                    ),
                )
                if _non_numeric and implicitly_numeric(definition):
                    raise ConceptValueKindUndeclared(
                        concept_id=definition.name, database=_database,
                        class_name=definition.class_name,
                        detail=(
                            f"{_non_numeric} value(s) do not parse as numbers, and the "
                            "concept is numeric only by default (no class, no numeric bounds)"
                        ),
                    )
                combined[concept_name] = _converted
        
        sort_keys = [col for col in id_columns if col]
        if index_column:
            sort_keys.append(index_column)
        if sort_keys:
            # 修复：确保sort_keys中的列都存在于combined中
            sort_keys = [k for k in sort_keys if k in combined.columns]
            
            if not sort_keys:
                # 如果没有有效的排序键，跳过排序
                pass
            else:
                # 修复：如果列名重复，先去重
                if combined.columns.duplicated().any():
                    # 保留第一个出现的列，删除重复的
                    combined = combined.loc[:, ~combined.columns.duplicated()]

                # 🚀 跳过中间排序：change_interval 使用 groupby 不需要预排序，
                # merge_concepts_r_style 会做最终排序。
                # 仅修复混合类型问题（DuckDB float64 + datetime64 concat → object）
                for key in sort_keys:
                    if key in combined.columns and combined[key].dtype == object:
                        if 'time' in key.lower() or key == 'charttime':
                            # Bug 32 fix: DuckDB返回float64(相对小时)，非DuckDB返回datetime64
                            # concat后变为object dtype — 统一为float
                            combined, numeric_vals = coerce_mixed_time_column(
                                combined,
                                key,
                                concept_id=concept_name,
                                database=(
                                    getattr(getattr(data_source, 'config', None), 'name', '')
                                    or 'unknown'
                                ),
                                id_columns=id_columns,
                                data_source=data_source,
                            )
                            combined[key] = numeric_vals
        combined = combined.reset_index(drop=True)
        from .dose_rate import HOURLY_BOUNDED, resolver_summary

        combined = resolver_summary(combined, id_columns, index_column, concept_name, definition, database=db_name)
        agg_value = self._coerce_final_aggregator(aggregator)
        if agg_value in (None, "auto"):
            fallback_agg = definition.aggregate
            if fallback_agg is not None:
                agg_value = self._coerce_final_aggregator(fallback_agg)

        # CRITICAL FIX: Avoid double aggregation issue
        # Strategy: Only use change_interval's aggregation (on relative time after floor)
        # Do NOT use _apply_aggregation before time alignment
        
        # 🔧 FIX: 确保 index_column 实际存在于 combined 中
        # 对于 id_tbl 类型的概念（如 los_icu），可能从表配置继承了 index_column，但数据中不包含该列
        if index_column and index_column not in combined.columns:
            index_column = None
        if (
            not index_column
            and combined.empty
            and empty_source_index_column in combined.columns
        ):
            index_column = empty_source_index_column
        
        # 如果数据为空，返回空 ICUTable
        if combined.empty:
            from .source_channel import drop_rank

            combined = drop_rank(combined)
            # A mapped logical concept whose sources matched nothing keeps
            # its declared boolean value type; zero rows carry no values.
            _empty_cls = getattr(definition, 'class_name', '')
            if (
                concept_name in combined.columns
                and 'lgl_cncpt' in (_empty_cls if isinstance(_empty_cls, list) else [_empty_cls])
                and combined[concept_name].dtype == object
            ):
                combined[concept_name] = combined[concept_name].astype(bool)
            return ICUTable(
                data=combined,
                id_columns=id_columns,
                index_column=index_column,  # 此时已验证存在或为 None
                value_column=concept_name,
                unit_column=None,
                time_columns=[col for col in time_columns if col and col in combined.columns],
            )
        
        # Only set unit_column if it actually exists in the combined data
        final_unit_column = unit_column if unit_column and unit_column in combined.columns else None
        
        # 🔧 FIX 2025-02-13: Skip change_interval for win_tbl target concepts
        # R ricu returns win_tbl format directly without time aggregation
        # 🔧 FIX 2026-02-15: Only skip for lgl_cncpt/fct_cncpt with target=win_tbl
        # num_cncpt/unt_cncpt (like dex) still need change_interval even with target=win_tbl
        # R ricu's load_concepts.num_cncpt always runs change_interval
        _cls = getattr(definition, 'class_name', '')
        _cls_list = _cls if isinstance(_cls, list) else [_cls]
        _is_true_win_tbl_class = any(c in ('lgl_cncpt', 'fct_cncpt') for c in _cls_list)
        is_win_tbl_target = getattr(definition, 'target', 'ts_tbl') == 'win_tbl' and _is_true_win_tbl_class
        
        # 🔧 FIX 2026-02: Skip change_interval for id_tbl target concepts (height, weight, etc.)
        # R ricu's load_id doesn't aggregate by time — it only does per-patient aggregation
        # (aggregate.id_tbl groups by meta_vars=id_cols, numeric→median)
        # If we apply change_interval first, we get median-of-means instead of median-of-all-values
        is_id_tbl_target = getattr(definition, 'target', 'ts_tbl') == 'id_tbl'
        
        # num_cncpt with target=win_tbl (like dex): needs expansion, not change_interval
        _is_num_win_tbl = (
            getattr(definition, 'target', 'ts_tbl') == 'win_tbl'
            and not _is_true_win_tbl_class  # Not lgl/fct
        )
        
        # Apply interval alignment and aggregation if interval is specified
        # BUT skip for win_tbl/id_tbl target concepts
        _hourly_branch = bool(
            interval is not None and index_column and index_column in combined.columns
            and not is_win_tbl_target and not is_id_tbl_target
        )
        if not _hourly_branch and interval is not None:
            # Discard internal flags for routes that skip the shared row bounds.
            combined = combined.drop(columns=[_SQL_ROW_BOUNDED_COLUMN, HOURLY_BOUNDED], errors="ignore")
        if _hourly_branch:
            # DEBUG
            from ..io.ts_utils import change_interval
            
            # Align time to ICU admission if requested (BEFORE any aggregation)
            if align_to_admission:
                # DEBUG
                if combined_dur_unit and "dur_var" in combined.columns:
                    from ..table.duration import set_dur_var_unit

                    set_dur_var_unit(combined, combined_dur_unit)
                combined = self._align_time_to_admission(
                    combined,
                    data_source,
                    id_columns,
                    index_column,
                    pre_admission_hours=(
                        self._pre_admission_hours_from_kwargs(kwargs)
                    ),
                    keep_post_discharge=concept_name in POST_DISCHARGE_OUTCOME_CONCEPTS,
                )
                
                # 🔧 FIX: _align_time_to_admission 可能会删除 intime/outtime 列
                # 需要重新检查 index_column 是否仍在 combined 中
                if index_column and index_column not in combined.columns:
                    # 尝试查找可能的时间列
                    # 🔧 FIX 2025-01-29: 添加 measuredat_minutes 支持 AUMC DuckDB 聚合返回的列名
                    time_cols = [c for c in combined.columns if c in ['start', 'charttime', 'measuredat', 'measuredat_minutes']]
                    if time_cols:
                        index_column = time_cols[0]
                    else:
                        # 没有有效的时间列，跳过 interval 处理
                        index_column = None
                
                # 如果 index_column 变成 None，跳过后续的 interval 处理
                if index_column is None:
                    from .source_channel import RANK_COLUMN, drop_rank

                    if _select_channels and RANK_COLUMN in combined.columns:
                        from .source_channel import select_preferred_channel

                        combined = select_preferred_channel(
                            combined,
                            value_column=concept_name,
                            id_columns=id_columns,
                            time_column=None,
                            minimum=definition.minimum,
                            maximum=definition.maximum,
                            per_stay=True,
                        )
                    combined = drop_rank(combined)
                    # 返回不带 interval 处理的数据
                    return ICUTable(
                        data=combined.reset_index(drop=True),
                        id_columns=id_columns,
                        index_column=None,
                        value_column=concept_name,
                        unit_column=final_unit_column if final_unit_column and final_unit_column in combined.columns else None,
                        time_columns=[col for col in time_columns if col and col in combined.columns],
                    )
                
                # DEBUG
            # Determine aggregation method for change_interval
            # This is the ONLY aggregation we should do (on relative time)
            # 🔧 FIX 2024-12-17: When agg_value is explicitly False, skip ALL aggregation
            # This is critical for vaso60 sub-concepts which need raw data for callback's own max aggregation
            if agg_value is False:
                agg_method = False  # Explicitly no aggregation
            else:
                agg_method = agg_value if agg_value not in (None, "auto") else None
                if agg_method in (None, "auto"):
                    agg_method = None
                
                # 🔧 FIX 2025-02: When callback is aggregate_fun('sum', ...), use 'sum' aggregation
                # in change_interval to preserve the sum semantics
                if agg_method is None and any(src.callback in _FAMILY_C_GAP_CALLBACKS for src in sources):
                    agg_method = "max"

                if agg_method is None and sources:
                    for src in sources:
                        if src.callback:
                            import re as re_module
                            agg_match = re_module.search(r"aggregate_fun\(['\"](\w+)['\"]", src.callback)
                            if agg_match:
                                agg_method = agg_match.group(1)  # e.g., 'sum'
                                break
                
                # 🔧 FIX 2026-03-13: For num_cncpt with target=win_tbl (like dex),
                # R ricu's expand.win_tbl uses raw (unfloored) start times to compute
                # end = floor(raw_start + dur). change_interval would floor start first,
                # causing floor(floored_start + dur) ≠ floor(raw_start + dur).
                # Skip change_interval entirely; expansion in _ensure_concept_loaded handles it.
                if _is_num_win_tbl:
                    agg_method = '__skip_change_interval__'
                
                # Default aggregation from the declared value kind (R ricu:
                # numeric median, logical any, character first), never from
                # the dtype a batch happened to produce.
                if agg_method is None:
                    if concept_name in combined.columns:
                        from .value_kind import declared_value_kind, default_aggregate

                        agg_method = default_aggregate(
                            declared_value_kind(definition, database=getattr(data_source.config, "name", "")),
                            nullable_status=any(_is_nullable_status_source(concept_name, src) for src in sources),
                        )
            
            # 🚀 CRITICAL FIX: Expand win_tbl data BEFORE change_interval
            # R ricu does: expand(win_tbl) -> change_interval(ts_tbl)
            # Without this, mech_vent with 3 events only returns 2 rows instead of 439
            # 🔧 FIX: Also check for 'stoptime' (used by prescriptions table) and 'stop' (used by AUMC drugitems)
            has_endtime = 'endtime' in combined.columns
            has_stoptime = 'stoptime' in combined.columns  # prescriptions uses stoptime
            has_duration = 'duration' in combined.columns
            # 🔧 FIX 2024-12-26: Also check for 'dur_var' column (from grp_mount_to_rate callback for HiRID dex, etc.)
            has_dur_var = 'dur_var' in combined.columns
            
            # 🔧 FIX 2024-12-17: 'stop' column should ONLY trigger expand if the concept has dur_var='stop' in its source definition
            # AUMC drugitems table always has start/stop columns, but only concepts with dur_var='stop' should be expanded
            # e.g., 'dex' has dur_var='stop' → expand; 'ins' has no dur_var → no expand
            has_stop = False
            if 'stop' in combined.columns:
                # Check if any source for this concept has dur_var='stop'
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
                if db_name and hasattr(definition, 'sources') and db_name in definition.sources:
                    db_sources = definition.sources[db_name]
                    if isinstance(db_sources, list):
                        for src in db_sources:
                            src_dict = src.__dict__ if hasattr(src, '__dict__') else src
                            if src_dict.get('dur_var') == 'stop':
                                has_stop = True
                                break
            
            # 🔧 FIX: Only expand true window concepts, NOT point event concepts
            # POINT_EVENT_CONCEPTS like 'abx' have endtime/stoptime columns from source tables
            # but should NOT be expanded - they use set_val(TRUE) callback for point events
            from ..utils.compat import (
                DURATION_CONCEPTS,
                MIXED_POINT_WINDOW_CONCEPTS,
                POINT_EVENT_CONCEPTS,
            )
            is_point_event = concept_name in POINT_EVENT_CONCEPTS
            is_duration_concept = concept_name in DURATION_CONCEPTS or concept_name.endswith('_dur')
            if data_source.config.name == 'hirid' and any(src.callback == 'hirid_duration' for src in sources):
                # R5C-HIRID-003: consumers need the true episode start to
                # reconstruct its end; hourly flooring shifts the whole span.
                agg_method = '__skip_change_interval__'
            
            # 🔧 FIX 2026-02-07: Skip expand for callbacks that already call expand internally
            # mimic_rate_cv/mimic_rate_mv, expand_intervals, etc. already handle time expansion
            # Re-expanding would cause issues (e.g., NaN endtime from inputevents_cv merge with inputevents_mv)
            callbacks_that_expand = [
                'mimic_rate_cv', 'mimic_rate_mv', 'miiv_angiotensin_rate', 'expand_intervals',
                'hirid_rate', 'hirid_rate_kg', 'hirid_duration',
                'eicu_rate', 'eicu_rate_kg',
                # Plain ``aumc_rate`` (AUMC insulin) only converts units, so
                # the generic expansion spreads it over start..stop; matching
                # it as a substring left 84% of infusion hours empty
                # (2026-11-04 audit round 4, R4-007).
                'aumc_rate_kg', 'aumc_rate_mass', 'aumc_rate_units', 'aumc_dur',
                'sic_rate_kg', 'sic_rate_units', 'sic_dur',
                # 🔧 FIX 2026-02-05: distribute_amount 内部已经处理时间展开，不需要再次 expand
                # MIMIC-III ins 概念使用 inputevents_mv 的 distribute_amount callback
                'distribute_amount',
                # Interval totals are allocated into ICU-hour bins internally.
                'distribute_volume_hourly',
            ]
            callback_already_expanded = False
            if sources:
                for src in sources:
                    cb = getattr(src, 'callback', None)
                    if cb:
                        for expand_cb in callbacks_that_expand:
                            if expand_cb in cb:
                                callback_already_expanded = True
                                break
                    if callback_already_expanded:
                        break
            
            # 🔧 FIX 2026-03-12: DO expand concepts with target="win_tbl"
            # R ricu expands win_tbl (starttime + dur_var) to hourly time series:
            # - fct_cncpt (mech_vent): expand + fill_gaps in load_concepts.fct_cncpt
            # - num_cncpt (dex): expand as part of change_interval then aggregate
            # Previously expansion was disabled, causing dex to have ~6 rows vs R's ~142.
            # WinTbl concepts used as dependencies (mech_vent for GCS) will be expanded;
            # the GCS callback handles both expanded (Path B: merge) and WinTbl (Path A: window_match).
            is_win_tbl_target_expand = getattr(definition, 'target', 'ts_tbl') == 'win_tbl'
            
            should_expand = (has_endtime or has_stoptime or has_stop or has_duration or has_dur_var) and not is_point_event and not is_duration_concept and not callback_already_expanded and not is_win_tbl_target_expand
            
            # DEBUG
            if DEBUG_MODE and (has_dur_var or has_endtime or has_stoptime):
                print(f"   🔍 DEBUG: should_expand={should_expand}, has_dur_var={has_dur_var}, has_endtime={has_endtime}, is_point_event={is_point_event}, callback_already_expanded={callback_already_expanded}, is_win_tbl_target={is_win_tbl_target}")
            if should_expand:
                from ..io.ts_utils import TimeAxisUnitError, expand
                
                # 🔧 FIX 2024-12-26: Handle dur_var column from grp_mount_to_rate callback
                # dur_var contains duration as Timedelta or numeric hours, calculate endtime = starttime + dur_var
                # 🔧 FIX 2026-03-12: Also handle case where endtime exists but has NaN
                # (multi-source concat: one source has endtime, other has dur_var)
                if has_dur_var:
                    dur_col = combined['dur_var']
                    start_col = combined[index_column]
                    
                    # Compute endtime from dur_var for rows that need it
                    needs_endtime = not has_endtime or (has_endtime and combined['endtime'].isna().any())
                    
                    if needs_endtime:
                        # Normalize dur_col to numeric hours
                        if 'timedelta' in str(dur_col.dtype).lower():
                            dur_numeric = dur_col.dt.total_seconds() / 3600.0
                        elif pd.api.types.is_numeric_dtype(dur_col):
                            dur_numeric = dur_col
                        else:
                            # Mixed or object dtype: try to_numeric, fallback to timedelta
                            dur_numeric = pd.to_numeric(dur_col, errors='coerce')
                            # For any remaining NaN that were timedelta strings
                            still_na = dur_numeric.isna() & dur_col.notna()
                            if still_na.any():
                                td = pd.to_timedelta(dur_col[still_na], errors='coerce')
                                dur_numeric.loc[still_na] = td.dt.total_seconds() / 3600.0
                        
                        if pd.api.types.is_datetime64_any_dtype(start_col):
                            endtime_from_dur = start_col + pd.to_timedelta(dur_numeric, unit='h')
                        else:
                            endtime_from_dur = start_col + dur_numeric
                        
                        if has_endtime:
                            # Fill NaN endtimes with computed values from dur_var
                            combined['endtime'] = combined['endtime'].fillna(endtime_from_dur)
                        else:
                            combined['endtime'] = endtime_from_dur
                    
                    has_endtime = True
                    # Drop dur_var to avoid confusion
                    combined = combined.drop(columns=['dur_var'])
                    has_dur_var = False
                
                # 🔧 FIX: When both endtime and stoptime exist (multi-source concepts like abx),
                # merge stoptime into endtime to handle rows from different tables
                if has_endtime and has_stoptime:
                    # Fill endtime nulls with stoptime values
                    combined['endtime'] = combined['endtime'].fillna(combined['stoptime'])
                    # Drop the stoptime column after merging
                    combined = combined.drop(columns=['stoptime'])
                    has_stoptime = False  # Reset flag since we merged it
                
                # 🔧 FIX: Merge stop column into endtime (for AUMC drugitems)
                if has_stop:
                    if has_endtime:
                        combined['endtime'] = combined['endtime'].fillna(combined['stop'])
                    else:
                        combined['endtime'] = combined['stop']
                    combined = combined.drop(columns=['stop'])
                    has_endtime = True
                    has_stop = False
                
                # Determine end column: prefer duration, then endtime, then stoptime
                if has_duration:
                    end_col = 'duration'
                elif has_endtime:
                    end_col = 'endtime'
                else:
                    end_col = 'stoptime'
                
                # Determine columns to keep (value columns + unit)
                keep_vars = [concept_name] if concept_name in combined.columns else []
                if final_unit_column and final_unit_column in combined.columns:
                    keep_vars.append(final_unit_column)
                
                # Additional value columns (not ID, not time, not end, not unit)
                # 🔧 FIX: Also exclude duration columns like {concept_name}_dur
                excluded = set(id_columns + [index_column, end_col])
                if final_unit_column:
                    excluded.add(final_unit_column)
                # Exclude all duration-related columns (they shouldn't be expanded)
                dur_cols = [col for col in combined.columns 
                           if col.endswith('_dur') or col == 'duration' or col.endswith('_duration')]
                excluded.update(dur_cols)
                
                value_cols = [col for col in combined.columns 
                             if col not in excluded and col != concept_name]
                keep_vars.extend(value_cols)
                
                # Expand windows to hourly time series
                try:
                    # RRT deliberately combines active point evidence (for
                    # example MIMIC-IV CRRT charting) with explicit treatment
                    # windows (procedureevents).  ``expand`` drops rows whose
                    # end time is null, so partition the mixed frame and add
                    # the point rows back after expanding only true windows.
                    point_rows = pd.DataFrame()
                    expansion_input = combined
                    if (
                (
                    concept_name in MIXED_POINT_WINDOW_CONCEPTS
                    or any(src.callback == "emar_nsaid_administration" for src in sources)
                )
                        and end_col in combined.columns
                        and index_column in combined.columns
                    ):
                        point_mask = (
                            combined[index_column].notna()
                            & combined[end_col].isna()
                        )
                        if concept_name in combined.columns:
                            point_mask &= combined[concept_name].notna()
                        if point_mask.any():
                            point_columns = list(dict.fromkeys([
                                *id_columns,
                                index_column,
                                *keep_vars,
                            ]))
                            point_columns = [
                                col for col in point_columns
                                if col in combined.columns and col != end_col
                            ]
                            point_rows = combined.loc[
                                point_mask, point_columns
                            ].copy()
                            expansion_input = combined.loc[~point_mask].copy()

                    if DEBUG_MODE:
                        print(f"   🔍 DEBUG: expand前, 行数={len(expansion_input)}, start_var={index_column}, end_var={end_col}")
                        print(f"   🔍 DEBUG: endtime样本: {expansion_input[end_col].head(3).tolist() if end_col in expansion_input.columns else 'N/A'}")
                    if (
                        not align_to_admission
                        and index_column in expansion_input.columns
                        and pd.api.types.is_numeric_dtype(expansion_input[index_column])
                        and index_column not in expansion_input.attrs.get("easyicu_time_columns", {})
                    ):
                        # Unaligned numeric axes keep the source clock (eICU
                        # minutes, SICdb seconds, ...). That unit is declared by
                        # the producer or the window is refused; it is never
                        # inferred from the values (lead-r13 sweep, #2). The
                        # refusal is a typed value failure, so the raw-row
                        # fallback below lets it through (delta4 D4-AXIS-CATCH).
                        raise TimeAxisUnitError(
                            "time_axis_unit_undeclared",
                            f"{concept_name}: unaligned numeric time axis {index_column!r} "
                            "declares no unit; window expansion needs a declared clock",
                        )
                    expanded = expand(
                        expansion_input,
                        start_var=index_column,
                        end_var=end_col,
                        step_size=interval,
                        id_cols=id_columns,
                        keep_vars=keep_vars,
                        end_inclusive=False,
                        numeric_time_unit="h" if align_to_admission else None,
                    )
                    if not point_rows.empty and not expanded.empty:
                        combined = pd.concat(
                            [expanded, point_rows],
                            ignore_index=True,
                            sort=False,
                        )
                    elif not point_rows.empty:
                        # An empty expansion carries object columns; concatenating
                        # it turned the point rows' hour column into objects that
                        # later parsed as 1970-01-01 (2026-11-04 audit round 3,
                        # M NEW-2: MIMIC-III CareVue-only other_vaso).
                        combined = point_rows.reset_index(drop=True)
                    else:
                        combined = expanded
                    if DEBUG_MODE:
                        print(f"   🔍 DEBUG: expand后, 行数={len(combined)}")
                    if verbose:
                        logger.info(f"   ✅ Expanded win_tbl '{concept_name}' to {len(combined)} rows")
                except TYPED_VALUE_FAILURES:
                    # An undeclared or unknown time-axis unit (or a failed exact
                    # aggregation) has no raw-row fallback.
                    raise
                except Exception as e:
                    # 🔧 2026-05-16: known issue — when start/end columns have
                    # mismatched dtypes (numeric hours vs datetime, mixed datetime
                    # precisions), expand() raises and we fall back to raw rows.
                    # The fallback is acceptable for boolean treatment-window
                    # concepts (delirium_tx, abx, etc.) since they don't strictly
                    # need hourly expansion to be informative. Log at INFO to
                    # avoid noise; bump to WARNING via EASYICU_VERBOSE_EXPAND=1.
                    import os as _os
                    if _os.environ.get('EASYICU_VERBOSE_EXPAND'):
                        logger.warning(f"Failed to expand win_tbl data for {concept_name}: {e}")
                    else:
                        logger.info(f"win_tbl expand skipped for {concept_name} (using raw rows): {e}")
                    # Continue without expansion
            
        if _hourly_branch or interval is None:
            # 🔧 FIX 2026-03-10: filter_bounds (min/max) BEFORE change_interval aggregation
            # R ricu load_concepts.num_cncpt actual flow:
            #   1. load_concepts(as_item(x)):
            #      - do_callback → expand (produces multiple rows per hour)
            #      - change_interval.data.table (only re-discretizes, does NOT aggregate duplicates)
            #   2. filter_bounds(res, min, max) → removes out-of-range individual values
            #   3. stats::aggregate(median) → final aggregation
            # easyicu's change_interval DOES aggregate, so filter_bounds must go BEFORE it.
            # Previously filter_bounds was incorrectly placed AFTER change_interval, causing
            # outlier values to participate in median aggregation (e.g. SIC epi_rate 1.9% error).
            # An SQL hourly sum was bounded per value; bounding its total again
            # drops in-range hours (eICU urine 3 x 2000 mL), unlike raw and ricu.
            _sql_bounded_rows = (
                combined[_SQL_ROW_BOUNDED_COLUMN].eq(True)
                if _SQL_ROW_BOUNDED_COLUMN in combined.columns
                else pd.Series(False, index=combined.index)
            )
            if _hourly_branch and HOURLY_BOUNDED in combined:
                # Source owners retain dev9's hourly validation mask (HiRID
                # mass/weight and eICU units/min medians). The active-time
                # mean must not remove an already accepted source hour.
                _sql_bounded_rows |= combined[HOURLY_BOUNDED].eq(True)
            if concept_name in combined.columns and not signed_sum_bounds:
                if definition.minimum is not None or definition.maximum is not None:
                    combined[concept_name] = pd.to_numeric(combined[concept_name], errors='coerce')
                    # Out-of-bounds values are dropped per row below, as in
                    # ricu; this read's per-stay counts are recorded first
                    # (source_bounds). Rows the SQL already bounded are in range
                    # by construction and were counted by their SQL owner.
                    from ..source_bounds import scope_active as _bounds_scope_active

                    if _bounds_scope_active() and id_columns and id_columns[0] in combined.columns:
                        from ..source_bounds import NATIVE_RATE_OUTPUT_STAGE, record_read_counts

                        _unbounded = ~_sql_bounded_rows.reindex(combined.index, fill_value=False).astype(bool)
                        _candidates = combined.loc[_unbounded, [id_columns[0], concept_name]]
                        _within = _candidates[concept_name].notna()
                        if definition.minimum is not None:
                            _within &= _candidates[concept_name] >= definition.minimum
                        if definition.maximum is not None:
                            _within &= _candidates[concept_name] <= definition.maximum
                        if isinstance(patient_ids, dict):
                            _read_stays = list(next(iter(patient_ids.values()), []))
                        else:
                            _read_stays = None if patient_ids is None else list(patient_ids)
                        table = "+".join(sorted({str(getattr(src, "table", "")) for src in sources}))
                        if interval is None and HOURLY_BOUNDED in combined:
                            # The source owner counted legacy hours. This pass
                            # counts the finalized native rates at their own grain.
                            table = NATIVE_RATE_OUTPUT_STAGE
                            _read_stays = _candidates[id_columns[0]].unique()
                        record_read_counts(
                            database=getattr(getattr(data_source, "config", None), "name", "unknown"),
                            concept=concept_name,
                            table=table,
                            stays=_read_stays,
                            frame=pd.DataFrame({
                                "stay": _candidates[id_columns[0]].to_numpy(),
                                "raw": _candidates[concept_name].notna().to_numpy().astype("int64"),
                                "bounded": _within.to_numpy().astype("int64"),
                            }),
                            id_column="stay", raw_column="raw", bounded_column="bounded",
                        )
                if definition.minimum is not None:
                    before_len = len(combined)
                    combined = combined[_sql_bounded_rows.reindex(combined.index) | (combined[concept_name] >= definition.minimum)]
                    if DEBUG_MODE and len(combined) < before_len:
                        print(f"   🔍 DEBUG: filter_bounds(pre-agg) min={definition.minimum}: {before_len} -> {len(combined)}")
                if definition.maximum is not None:
                    before_len = len(combined)
                    combined = combined[_sql_bounded_rows.reindex(combined.index) | (combined[concept_name] <= definition.maximum)]
                    if DEBUG_MODE and len(combined) < before_len:
                        print(f"   🔍 DEBUG: filter_bounds(pre-agg) max={definition.maximum}: {before_len} -> {len(combined)}")
                if definition.minimum is not None or definition.maximum is not None:
                    combined = combined.dropna(subset=[concept_name])
            combined = combined.drop(columns=[_SQL_ROW_BOUNDED_COLUMN, HOURLY_BOUNDED], errors="ignore")

        if _hourly_branch:
            if _select_channels:
                from .source_channel import select_preferred_channel

                combined = select_preferred_channel(
                    combined,
                    value_column=concept_name,
                    id_columns=id_columns,
                    time_column=index_column,
                    window_hours=getattr(definition, "source_channel_window_hours", None),
                    minimum=definition.minimum,
                    maximum=definition.maximum,
                    time_in_hours=align_to_admission,
                    per_stay=_channel_per_stay,
                )

            # Create ICUTable temporarily to use change_interval
            combined = _normalize_join_clock(combined)
            temp_table = ICUTable(
                data=combined,
                id_columns=id_columns,
                index_column=index_column,
                value_column=concept_name,
                unit_column=final_unit_column if final_unit_column and final_unit_column in combined.columns else None,
                time_columns=[col for col in time_columns if col],
            )
            # 🚀 传播 DuckDB 预聚合标记：单源 DuckDB → 无需 change_interval groupby
            if len(frames) <= 1 and _duckdb_source_count == 1:
                temp_table._pre_aggregated = True

            fill_missing = self._should_fill_gaps(concept_name, definition)
            fill_method = self._get_fill_method(concept_name, definition)
            
            # DEBUG
            if DEBUG_MODE:
                print(f"   🔍 DEBUG: change_interval前, 行数={len(combined)}")
            
            # 🔧 FIX 2026-03-13: Skip change_interval for num_cncpt win_tbl (like dex).
            # R ricu's expand.win_tbl uses raw start times: end = floor(raw_start + dur).
            # change_interval floors start first, causing precision loss:
            # floor(2.9 + 0.2)=3 vs floor(floor(2.9) + 0.2)=floor(2.2)=2
            if agg_method != '__skip_change_interval__' and not (
                is_duration_concept
            ):
                urine_receipts = None
                if concept_name == 'urine':
                    from ..scores.urine_output import source_availability

                    urine_receipts = source_availability(
                        combined, id_columns, index_column, interval, defer_gaps=True
                    )
                # Apply interval change with aggregation (SINGLE aggregation on relative time)
                from ..concept_output_sources import SPECIMEN_STATUS_OUTPUT_COLUMNS

                combined_result = change_interval(
                    temp_table,
                    interval=interval,
                    aggregation=agg_method,
                    fill_gaps=fill_missing,
                    fill_method=fill_method,
                    copy=False,
                    time_unit="hours",
                    # An hour publishes its weakest specimen evidence.
                    column_aggregations={
                        column: "min" for column in SPECIMEN_STATUS_OUTPUT_COLUMNS.get(concept_name, ())
                    },
                )
                
                # Extract data if ICUTable is returned
                if hasattr(combined_result, 'data'):
                    combined = combined_result.data
                    if DEBUG_MODE:
                        print(f"   🔍 DEBUG: change_interval后, 行数={len(combined)}")
                    # 更新index_column：change_interval可能改变了时间列名(如变为'start')
                    if hasattr(combined_result, 'index_column') and combined_result.index_column:
                        index_column = combined_result.index_column
                else:
                    combined = combined_result
                    if DEBUG_MODE:
                        print(f"   🔍 DEBUG: change_interval后(raw), 行数={len(combined)}")
                if urine_receipts is not None:
                    combined = combined.drop(columns=['_urine_source_lag_h', '_urine_first_lag_h', '_urine_availability_lag_h'], errors='ignore').merge(
                        urine_receipts, on=[*id_columns, index_column], how='left', validate='many_to_one',
                    )
        elif align_to_admission:
            # Just alignment, no interval/aggregation
            # True win_tbl concepts bypass the interval branch above, where
            # the concat-level duration declaration is normally restored.
            # Restore that declaration before admission alignment so the
            # duration cannot be mistaken for an already-hour-valued number.
            if combined_dur_unit and "dur_var" in combined.columns:
                from ..table.duration import set_dur_var_unit

                set_dur_var_unit(combined, combined_dur_unit)
            combined = self._align_time_to_admission(
                combined,
                data_source,
                id_columns,
                index_column,
                pre_admission_hours=(
                    self._pre_admission_hours_from_kwargs(kwargs)
                ),
                keep_post_discharge=concept_name in POST_DISCHARGE_OUTCOME_CONCEPTS,
                clip_icu_episode=not is_id_tbl_target,
                preserve_relative_timedelta=native_mimic_urine,
            )
            if is_win_tbl_target and interval is not None and not (
                _WINDOW_DURATION_COLUMNS | {f"{concept_name}_dur"}
            ) & set(combined.columns):
                combined = _floor_point_windows_to_interval(
                    combined, index_column, interval
                )
        if kwargs.get("_native_source_channel"):
            lower = definition.minimum if definition.minimum is not None else -np.inf
            upper = definition.maximum if definition.maximum is not None else np.inf
            combined = combined[combined[concept_name].between(lower, upper)]

        if is_id_tbl_target and concept_name == "weight":
            # Validate converted kilograms before ranking sources and reducing the stay.
            values = combined[concept_name]
            if definition.minimum is not None:
                values = values.mask(values.lt(definition.minimum))
            if definition.maximum is not None:
                values = values.mask(values.gt(definition.maximum))
            combined[concept_name] = values

        if _select_channels:
            from .source_channel import RANK_COLUMN, select_preferred_channel

            if RANK_COLUMN in combined.columns:
                combined = select_preferred_channel(
                    combined,
                    value_column=concept_name,
                    id_columns=id_columns,
                    time_column=index_column,
                    window_hours=getattr(definition, "source_channel_window_hours", None),
                    minimum=definition.minimum,
                    maximum=definition.maximum,
                    time_in_hours=align_to_admission,
                    per_stay=_channel_per_stay,
                    native_time=bool(kwargs.get("_native_source_channel")),
                )

        dropped_clocks = int(combined[index_column].isna().sum()) if native_mimic_urine and index_column else 0
        native_urine_receipts = None
        combined = _normalize_join_clock(combined)
        if concept_name == 'urine' and interval is None and index_column:
            from ..scores.urine_output import source_availability

            native_urine_receipts = source_availability(
                combined, id_columns, index_column, None, defer_gaps=True
            )
        if signed_sum_bounds and concept_name in combined.columns:
            from .signed_volume import bound_signed_total

            if interval is None:
                # Native-time requests still net simultaneous channels before
                # assessing urine bounds; do not return individual signed terms.
                keys = [*id_columns, index_column]
                if not index_column or any(key not in combined for key in keys):
                    raise ValueError("Signed irrigation sum requires patient and time keys")
                from ..utils.exact_sum import exact_groupby_sum

                combined = exact_groupby_sum(
                    combined, keys, concept_name, min_count=1, dropna=native_mimic_urine, sort=True
                )
            combined = bound_signed_total(
                combined, concept_name, definition.minimum, definition.maximum
            )

        if native_urine_receipts is not None:
            combined = combined.merge(native_urine_receipts, on=[*id_columns, index_column], how='left', validate='many_to_one')
        if concept_name == 'urine' and '_urine_first_at' in combined:
            from ..scores.urine_output import retained_source_gaps

            combined = retained_source_gaps(combined, id_columns, index_column)
        if native_mimic_urine and index_column in combined:
            # Net on integer nanoseconds. Project to relative minutes
            # only after attaching receipts, since distinct totals can share a minute.
            minutes = combined[index_column] // pd.Timedelta(minutes=1)
            combined[index_column] = minutes / 60.0
            combined.attrs["unparseable_urine_clocks"] = dropped_clocks
        from ..concept_output_sources import SPECIMEN_STATUS_OUTPUT_COLUMNS

        if concept_name in SPECIMEN_STATUS_OUTPUT_COLUMNS:
            from .source_channel import decode_specimen_status

            combined = decode_specimen_status(combined, SPECIMEN_STATUS_OUTPUT_COLUMNS[concept_name])

        # Other numeric concepts retain pre-aggregation bounds.
        
        # 🔧 NOTE: 不过滤负时间（入ICU前的数据），ricu 保留这些数据
        # 例如：AUMC esr measuredat=-2 表示入院前2小时的数据，ricu 也保留
        
        # 最终验证：确保index_column存在于combined中
        if index_column and index_column not in combined.columns:
            # 尝试查找可能的时间列
            # 🔧 FIX 2025-01-29: 添加 measuredat_minutes 支持 AUMC DuckDB 聚合返回的列名
            time_cols = [c for c in combined.columns if c in ['start', 'charttime', 'measuredat', 'measuredat_minutes', index_column]]
            if time_cols:
                index_column = time_cols[0]
            else:
                # 没有有效的时间列，设为None
                index_column = None
        
        # NOTE: An earlier WinTbl conversion path keyed on `definition.target == 'win_tbl'`
        # was permanently gated behind `if False`; it had unresolved endtime handling
        # and is fully superseded by the `_any_win_tbl` block below (which uses the
        # `dur_var` column produced by upstream expansion). Removed to keep this
        # function unambiguous. See git history for the original draft if needed.

        if concept_name == "infusionoffset" and index_column and index_column in combined.columns:
            combined[concept_name] = combined[index_column]
            combined = combined.drop(columns=["drugrate"], errors="ignore")
        
        # 🔧 FIX 2025-02-14: For win_tbl target concepts that have dur_var column,
        # return WinTbl instead of ICUTable so that fwd_concept can properly
        # detect the WinTbl and preserve dur_var for concepts like ett_gcs
        # 🔧 FIX 2026-03-13: Use broader condition — ANY concept with target='win_tbl'
        # (not just lgl/fct). num_cncpt win_tbl (dex) also needs WinTbl return path
        # so _ensure_concept_loaded can expand it with proper clamping.
        _any_win_tbl = getattr(definition, 'target', 'ts_tbl') == 'win_tbl'
        if _any_win_tbl and 'dur_var' in combined.columns and index_column:
            # 🔧 FIX: Ensure dur_var is numeric (can become object after pd.concat with NaN)
            # pd.to_numeric on a timedelta column yields NANOSECONDS, which any
            # downstream unit reading would misread by ~10 orders of magnitude —
            # convert those through the declared-unit helper instead.
            if pd.api.types.is_timedelta64_dtype(combined['dur_var']):
                from ..table.duration import UNIT_HOURS, set_dur_var_unit

                combined['dur_var'] = (
                    combined['dur_var'].dt.total_seconds() / 3600.0
                )
                set_dur_var_unit(combined, UNIT_HOURS)
            else:
                combined['dur_var'] = pd.to_numeric(
                    combined['dur_var'], errors='coerce'
                )
            # Separate rows: with dur_var (WinTbl sources) and without (TsTbl sources)
            ts_source_rows = combined[combined['dur_var'].isna()].copy()
            combined = combined.dropna(subset=['dur_var'])
            
            # R5: keep both endpoints and all same-hour categories intact.
            # Only the interval materializer may quantize a window's start.

            win_tbl = WinTbl(
                data=combined,
                id_vars=id_columns,
                index_var=index_column,
                dur_var='dur_var',
                dur_unit=(
                    combined_dur_unit
                    if preserve_source_clock and not get_dur_var_unit(combined)
                    else None
                ),
                # The grid this table was loaded for. The raw cache compares it
                # with each request; it is never derived from the rows.
                interval=interval,
            )
            # 🔧 FIX 2026-03-11: Save TsTbl source rows for later expansion
            # These rows came from sources without dur_var (e.g., eICU infusiondrug, MIMIC inputevents_cv)
            # They'll be combined with expanded WinTbl rows in _ensure_concept_loaded
            win_tbl._ts_source_rows = ts_source_rows
            return win_tbl
        
        if db_name == "aumc" and is_win_tbl_target and interval is not None and index_column:
            from .aumc_intervals import collapse_window_points

            combined = collapse_window_points(
                combined, ids=id_columns, index_col=index_column, value_col=concept_name,
                logical='lgl_cncpt' in _cls_list, interval=interval,
            )

        try:
            return ICUTable(
                data=combined,
                id_columns=id_columns,
                index_column=index_column,  # Already updated for eICU if needed
                value_column=concept_name,
                unit_column=final_unit_column if final_unit_column and final_unit_column in combined.columns else None,
                time_columns=[col for col in time_columns if col],
            )
        except KeyError as exc:
            if concept_name == "infusionoffset" and index_column and index_column in combined.columns:
                combined[concept_name] = combined[index_column]
                combined = combined.drop(columns=["drugrate"], errors="ignore")
                return ICUTable(
                    data=combined,
                    id_columns=id_columns,
                    index_column=index_column,
                    value_column=concept_name,
                    unit_column=final_unit_column if final_unit_column and final_unit_column in combined.columns else None,
                    time_columns=[col for col in time_columns if col],
                )
            raise exc
    
    def _icu_episode_bounds(
        self,
        data_source: ICUDataSource,
        table: str,
        columns: List[str],
        *,
        unique_on: Optional[str] = None,
        optional: tuple = (),
    ) -> pd.DataFrame:
        """Load and cache the stay-level table one episode window reads.

        ``optional`` columns are kept when the table has them (a MIMIC
        ``icustays`` without ``los`` still bounds by ``outtime``).

        A failed read is a typed failure: an unclipped frame would publish
        rows outside the episode (lead-r13; the former eICU/MIMIC warmups
        swallowed this and returned the frame unclipped).
        """

        db_name = getattr(getattr(data_source, "config", None), "name", "")
        try:
            frame = self._stay_table(data_source, table)
            keep = list(columns) + [c for c in optional if c in frame.columns and c not in columns]
            frame = frame[keep].copy()
        except StorageIntegrityError:
            raise
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            from .errors import ConceptTableReadError

            raise ConceptTableReadError(
                database=db_name,
                table=table,
                stage="icu_episode_window",
                detail=f"{type(exc).__name__}: {exc}",
                cause=exc,
            ) from exc
        if unique_on is not None:
            frame = frame.drop_duplicates(subset=[unique_on], keep="last")
        return frame

    def _stay_table(
        self,
        data_source: ICUDataSource,
        table: str,
        *,
        stays: Optional[Iterable[object]] = None,
        columns: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """The batch owner of one stay-origin table: read once, every column.

        Within a top-level ``load_concepts`` call the table is read once,
        restricted to the batch's stays (``_batch_stays``) when the table
        carries the batch's id column, with all its columns; every reader of
        the call gets a row/column subset of that frame. Rows keep the
        table's order, so a subset equals the filtered read it replaces.
        Without a batch scope (or an id the table lacks) the whole table is
        read once. ``stays`` outside the batch scope are read directly.
        Caching every column means a narrower first reader can never narrow
        a later one (a cache that held only ``intime`` once widened a clip).
        """

        from ..datasource import FilterOp, FilterSpec
        from .stay_tables import stay_table_frame

        scope = getattr(self, "_batch_stays", None)
        get_table = getattr(getattr(data_source, "config", None), "get_table", None)
        declared = {
            str(name).casefold()
            for name in (
                (getattr(get_table(table), "columns", None) or {}) if get_table else {}
            )
        }
        id_col = scope[0] if scope is not None else None
        if id_col is not None and id_col.casefold() not in declared:
            # A table without the batch's id (or without a schema to tell)
            # is read whole, as before.
            scope, id_col = None, None
        wanted = None if stays is None else frozenset(stays)
        if wanted is not None and (scope is None or not wanted <= scope[1]):
            # Outside the batch scope: the exact filtered read, uncached.
            if id_col is None:
                icustay = getattr(data_source.config, "id_configs", {}).get("icustay")
                id_col = icustay.id if icustay is not None else None
            def exact() -> pd.DataFrame:
                loaded = data_source.load_table(
                    table,
                    columns=None if columns is None else list(columns),
                    filters=[FilterSpec(id_col, FilterOp.IN, sorted(wanted, key=repr))],
                    verbose=False,
                )
                return loaded.data if hasattr(loaded, "data") else loaded

            return stay_table_frame(data_source, table, None, exact, cache=False)

        def read() -> pd.DataFrame:
            filters = (
                None if scope is None
                else [FilterSpec(id_col, FilterOp.IN, sorted(scope[1], key=repr))]
            )
            loaded = data_source.load_table(table, filters=filters, verbose=False)
            return loaded.data if hasattr(loaded, "data") else loaded

        # Verified against the unit's source binding whether served from the
        # payload cache or from disk: a changed, swapped or vanished file is
        # a StorageIntegrityError, never a frame (Codex delta3, delta8c).
        # Unscoped (a whole-cohort call) is cached as stays ``None``.
        frame = stay_table_frame(data_source, table, scope, read)
        if wanted is not None:
            column = next(c for c in frame.columns if c.casefold() == id_col.casefold())
            frame = frame.loc[frame[column].isin(wanted)].reset_index(drop=True)
        if columns is not None:
            frame = frame[list(columns)]
        return frame.copy()

    def _icu_episode_window(
        self,
        data_source: ICUDataSource,
        *,
        stay_column: Optional[str] = None,
        pre_admission_hours: Optional[float] = None,
        keep_post_discharge: bool = False,
    ):
        """Return the ICU episode window both extraction paths clip with.

        This is the single owner of the per-database window: the pandas path
        (``_align_time_to_admission``) and every DuckDB aggregation entry
        point (which filters raw event hours before the hour floor) take
        their bounds from here.  ``None`` means the database has no episode
        clip (community releases publish origin-subtracted hours only).
        """

        from ..utils.icu_window import IcuEpisodeWindow
        from ..utils.time_units import (
            ICU_TIME_FALLBACK_LIMIT_HOURS,
            ICU_TIME_POST_DISCHARGE_HOURS,
            ICU_TIME_PRE_ADMISSION_HOURS,
        )

        db_name = getattr(getattr(data_source, "config", None), "name", "") or ""
        pre = (
            float(pre_admission_hours)
            if pre_admission_hours is not None
            else float(ICU_TIME_PRE_ADMISSION_HOURS)
        )
        post = float(ICU_TIME_POST_DISCHARGE_HOURS)
        fallback = float(ICU_TIME_FALLBACK_LIMIT_HOURS)
        icustay_cfg = getattr(data_source.config, "id_configs", {}).get("icustay")
        if stay_column is None:
            stay_column = icustay_cfg.id if icustay_cfg is not None else None

        def window(upper_by_stay, keep_post=keep_post_discharge):
            if upper_by_stay is not None:
                upper_by_stay = upper_by_stay.loc[upper_by_stay.index.notna()]
                upper_by_stay.index = pd.Index(
                    pd.to_numeric(upper_by_stay.index).astype(np.int64)
                )
                upper_by_stay = upper_by_stay.groupby(level=0, sort=False).max()
            return IcuEpisodeWindow(
                pre_admission_hours=pre,
                default_upper_hours=fallback,
                upper_by_stay=upper_by_stay,
                keep_post_discharge=keep_post,
            )

        if db_name in {"eicu", "eicu_demo"}:
            if stay_column is None:
                raise ConceptError("eICU episode window requires a stay identifier")
            bounds = self._icu_episode_bounds(
                data_source, "patient", [stay_column, "unitdischargeoffset"],
                unique_on=stay_column,
            )
            return window(_eicu_episode_upper_by_stay(
                bounds, stay_column=stay_column,
                post_discharge_hours=post, fallback_hours=fallback,
            ))
        if db_name in ("mimic", "miiv") or db_name.startswith("mimic"):
            if stay_column is None:
                raise ConceptError("MIMIC episode window requires a stay identifier")
            table = icustay_cfg.table if icustay_cfg is not None and icustay_cfg.table else "icustays"
            shared = getattr(self, "_icustays_cache", None)
            if (
                shared is not None
                and stay_column in shared.columns
                and ("los" in shared.columns or {"intime", "outtime"} <= set(shared.columns))
            ):
                # A shared icustays cache that carries the episode end is the
                # same table; one holding only intime is not used.
                bounds = shared
            else:
                bounds = self._icu_episode_bounds(
                    data_source, table, [stay_column], optional=("intime", "outtime", "los"),
                )
            return window(_mimic_episode_upper_by_stay(
                bounds, stay_column=stay_column,
                post_discharge_hours=post, fallback_hours=fallback,
            ))
        if db_name == "aumc":
            stay_column = stay_column or "admissionid"
            bounds = self._icu_episode_bounds(
                data_source, "admissions", [stay_column, "admittedat", "dischargedat"],
                unique_on=stay_column,
            )
            upper = _aumc_episode_upper_hours(
                bounds["admittedat"], bounds["dischargedat"],
                scale=_AUMC_LOADED_UNITS_PER_HOUR,
                post_discharge_hours=post, fallback_hours=fallback,
            )
            return window(pd.Series(upper.to_numpy(), index=bounds[stay_column].to_numpy()))
        if db_name in {"sic", "sic_demo"}:
            stay_column = stay_column or "CaseID"
            bounds = self._icu_episode_bounds(
                data_source, "cases", [stay_column, "ICUOffset", "TimeOfStay"],
            )
            return window(_sic_episode_upper_by_stay(
                bounds, stay_column=stay_column,
                post_discharge_hours=post, fallback_hours=fallback,
            ))
        if db_name == "hirid":
            # HiRID has no discharge clock; the 366-day sanity bound applies
            # to every row, outcomes included.
            return window(None, keep_post=False)
        return None

    def _aumc_admission_times(
        self, data_source: ICUDataSource, primary_id: str
    ) -> pd.DataFrame:
        """One row per AUMC admission: its admittedat and dischargedat clocks."""
        try:
            admission_times = getattr(self, "_aumc_admissions_cache", None)
            if (
                admission_times is None
                or primary_id not in admission_times.columns
                or "admittedat" not in admission_times.columns
                or "dischargedat" not in admission_times.columns
            ):
                admissions = data_source.load_table(
                    "admissions",
                    columns=[primary_id, "admittedat", "dischargedat"],
                    verbose=False,
                )
                admission_times = (
                    admissions.data if hasattr(admissions, "data") else admissions
                )
                if "dischargedat" not in admission_times.columns:
                    admission_times = admission_times.copy()
                    admission_times["dischargedat"] = pd.NA
                admission_times = (
                    admission_times[[primary_id, "admittedat", "dischargedat"]]
                    .drop_duplicates(subset=[primary_id], keep="last")
                    .copy()
                )
                self._aumc_admissions_cache = admission_times
            return admission_times
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            raise ValueError(
                "AUMC time alignment requires admissions.admittedat"
            ) from exc

    def _align_time_to_admission(
        self,
        data: pd.DataFrame,
        data_source: ICUDataSource,
        id_columns: List[str],
        index_column: str,
        time_columns: Optional[List[str]] = None,
        pre_admission_hours: Optional[float] = None,
        keep_post_discharge: bool = False,
        clip_icu_episode: bool = True,
        preserve_relative_timedelta: bool = False,
    ) -> pd.DataFrame:
        """Align time column to ICU admission time as anchor (R ricu as_dt_min).

        ``keep_post_discharge`` keeps events after the post-discharge
        allowance: an outcome status such as in-hospital death is recorded
        after ICU discharge by definition (audit round 2, R2-03: SICdb deaths
        more than 24 h after ICU discharge, and AUMC deaths 24-72 h after it,
        were dropped, lowering mortality).

        ``clip_icu_episode=False`` keeps every row of the stay.  id_tbl
        concepts (weight, height) aggregate one value per stay over all of
        its rows, as ricu does; a height charted at hospital admission days
        before the ICU stay is still that patient's height (lead-r13).
        
        Converts absolute time to relative time (hours or minutes since ICU admission).
        This replicates R ricu's behavior where time is relative to admission.
        
        Args:
            data: Input DataFrame with time column
            data_source: Data source instance
            id_columns: ID columns (e.g., ['stay_id'])
            index_column: Time column name (e.g., 'charttime')
            time_columns: Additional time columns to convert (e.g., ['stop', 'mech_vent_dur'])
            
        Returns:
            DataFrame with time converted to hours since ICU admission
        """

        if index_column == "__time":
            # Ventilation windows pair these hours with the original absolute times.
            # Carry row positions through both the admission join and episode clipping.
            rows = pd.RangeIndex(len(data))
            window_time = "_vent_window_time"
            aligned = self._align_time_to_admission(
                data.rename(columns={index_column: window_time}).assign(
                    _vent_window_row=rows
                ),
                data_source,
                id_columns,
                window_time,
                time_columns,
                pre_admission_hours=pre_admission_hours,
                keep_post_discharge=keep_post_discharge,
                clip_icu_episode=clip_icu_episode,
            )
            hours = aligned.set_index("_vent_window_row")[window_time].reindex(rows)
            return data.assign(**{index_column: hours.to_numpy()})
        from ..table.duration import (
            UNIT_HOURS,
            get_dur_var_unit,
            resolve_dur_var_hours,
            set_dur_var_unit,
        )

        dur_unit = get_dur_var_unit(data)

        def _normalize_duration_to_hours(frame):
            nonlocal dur_unit
            if "dur_var" not in frame.columns:
                return frame
            if dur_unit and not get_dur_var_unit(frame):
                set_dur_var_unit(frame, dur_unit)
            if pd.api.types.is_numeric_dtype(
                frame["dur_var"]
            ) or pd.api.types.is_timedelta64_dtype(frame["dur_var"]):
                frame["dur_var"] = resolve_dur_var_hours(frame)
                set_dur_var_unit(frame, UNIT_HOURS)
                dur_unit = UNIT_HOURS
            return frame

        # eICU和AUMC时间列需要特殊处理
        # eICU uses offset columns (labresultoffset, observationoffset, etc.) which are
        # already in MINUTES from ICU admission. Convert to HOURS for consistency.
        # AUMC times are ABSOLUTE timestamps in MINUTES (converted from ms in datasource.py).
        # For AUMC, we need to subtract admittedat to get relative time since ICU admission.
        db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
        if db_name in {"zhejiang_eicu", "jinhua", "zigong"}:
            if data.empty or not index_column or index_column not in data.columns:
                return data
            # The DuckDB producer already emits canonical relative hours.
            if index_column == "charttime":
                _normalize_duration_to_hours(data)
                return data
            primary_id = next(
                (column for column in id_columns if column in data.columns), None
            )
            if primary_id is None or index_column in id_columns:
                return data
            icustay_cfg = data_source.config.id_configs.get("icustay")
            if (
                icustay_cfg is None
                or not icustay_cfg.table
                or not icustay_cfg.start
            ):
                raise ConceptError(
                    f"{db_name} time alignment requires a declared stay origin"
                )
            origin_column = icustay_cfg.start
            frame = data.copy()
            source_contains_origin = origin_column in frame.columns
            if not source_contains_origin:
                try:
                    origins = data_source.load_table(
                        icustay_cfg.table,
                        columns=[primary_id, origin_column],
                        verbose=False,
                    )
                    origin_frame = origins.data if hasattr(origins, "data") else origins
                    origin_frame = origin_frame[
                        [primary_id, origin_column]
                    ].drop_duplicates(subset=[primary_id], keep="last")
                    frame = frame.merge(
                        origin_frame,
                        on=primary_id,
                        how="left",
                        validate="many_to_one",
                    )
                except TYPED_VALUE_FAILURES:
                    raise  # a typed failure keeps its type (D10D)
                except Exception as exc:
                    raise ConceptError(
                        f"{db_name} time alignment failed while loading "
                        f"{icustay_cfg.table}.{origin_column}: {exc!r}"
                    ) from exc
            origin = pd.to_numeric(frame[origin_column], errors="coerce")
            if origin.notna().sum() == 0:
                raise ConceptError(
                    f"{db_name} time alignment found no usable stay origins"
                )
            scale = {
                "zhejiang_eicu": 24.0,
                "jinhua": 1.0 / 60.0,
                "zigong": 1.0,
            }[db_name]
            columns_to_convert = {index_column}
            if time_columns:
                columns_to_convert.update(
                    column for column in time_columns if column in frame.columns
                )
            for column in columns_to_convert:
                if column in frame.columns and pd.api.types.is_numeric_dtype(
                    frame[column]
                ):
                    frame[column] = (
                        pd.to_numeric(frame[column], errors="coerce") * scale
                    ) - origin
            if not source_contains_origin and index_column != origin_column:
                frame = frame.drop(columns=[origin_column])
            _normalize_duration_to_hours(frame)
            return frame

        if db_name in ['eicu', 'eicu_demo']:
            # eICU时间列是相对于入院时间的offset,单位是分钟
            # 转换为小时以与其他数据库保持一致
            
            # 收集所有需要转换的时间列
            cols_to_convert = set()
            if index_column and index_column in data.columns:
                cols_to_convert.add(index_column)
            
            # 添加额外的时间列 (如 stop 等)
            if time_columns:
                for col in time_columns:
                    if col and col in data.columns:
                        if not col.endswith('_dur'):
                            cols_to_convert.add(col)
            
            # 自动检测其他可能的时间列。dur_var follows its own declared
            # unit contract and must not be divided as though it were an
            # absolute offset.
            for col in data.columns:
                if col in ['start', 'stop']:
                    if pd.api.types.is_numeric_dtype(data[col]):
                        cols_to_convert.add(col)
            
            # 转换所有时间列（从分钟到小时）— 统一走 time_units（单一来源）
            from ..utils.time_units import minutes_to_hours_series
            for col in cols_to_convert:
                if col in data.columns and pd.api.types.is_numeric_dtype(data[col]):
                    data[col] = minutes_to_hours_series(data[col])
            _normalize_duration_to_hours(data)
            # 2026-09-19 v6: eICU producer-layer ICU-episode bound (MIMIC
            # bcb5032f / AUMC precedent). Raw eICU offsets carry corrupt
            # far-out values (e.g. lab labresultoffset -52,578,464 min for
            # two stays -> -876,308 h after /60); unclipped
            # hourly SOFA fill_gaps then spans ~1.75M rows/stay and trips
            # the sep3 replay bound (DerivationContextError). The native-v2
            # publisher enforces the same [-24h, los_icu+24h] window, so
            # pre-clipped staging stays publication-identical. Phenotype
            # lookbacks (e.g. kdigo 168h) arrive via pre_admission_hours
            # and are honoured. Vectorized map/filter only.
            if index_column and index_column in data.columns:
                from ..utils.time_units import (
                    ICU_TIME_FALLBACK_LIMIT_HOURS,
                    ICU_TIME_POST_DISCHARGE_HOURS,
                    ICU_TIME_PRE_ADMISSION_HOURS,
                )

                allowed_pre_hours = (
                    float(pre_admission_hours)
                    if pre_admission_hours is not None
                    else float(ICU_TIME_PRE_ADMISSION_HOURS)
                )
                if not np.isfinite(allowed_pre_hours) or allowed_pre_hours < 0:
                    raise ValueError(
                        "pre_admission_hours must be a finite non-negative number"
                    )
                stay_col = next(
                    (col for col in id_columns if col in data.columns),
                    None,
                )
                if stay_col is None and "patientunitstayid" in data.columns:
                    stay_col = "patientunitstayid"
                if stay_col is not None:
                    # One window owner for this clip and the DuckDB pre-floor
                    # filter. A failed patient read raises: the former
                    # ``except Exception: pass`` published unclipped rows.
                    window = self._icu_episode_window(
                        data_source,
                        stay_column=stay_col,
                        pre_admission_hours=allowed_pre_hours,
                        keep_post_discharge=keep_post_discharge,
                    )
                    event_hours = pd.to_numeric(
                        data[index_column], errors="coerce"
                    )
                    event_hours.index = data.index
                    upper_hours = window.upper_for(data[stay_col])
                    data = data if not clip_icu_episode else _quarantine_rows_outside_icu_episode(
                        data,
                        event_hours=event_hours,
                        upper_hours=upper_hours,
                        allowed_pre_hours=allowed_pre_hours,
                        db_label="eICU",
                        keep_post_discharge=keep_post_discharge,
                    )
            return data

        if db_name == 'aumc':
            # AUMC timestamps are milliseconds from a database-wide epoch.
            # The bucketed loader converts them to absolute minutes, so every
            # timed column still has to subtract this admission's admittedat.
            # Keeping the absolute clock happened to look correct for first
            # admissions (whose admittedat is often zero) but shifted later
            # admissions by up to ~100,000 hours while native-v2 claimed that
            # charttime was relative to ICU admission.
            
            # 收集所有需要转换的时间列
            cols_to_convert = set()
            if index_column and index_column in data.columns:
                cols_to_convert.add(index_column)
            
            if time_columns:
                for col in time_columns:
                    if col and col in data.columns:
                        if not col.endswith('_dur'):
                            cols_to_convert.add(col)
            
            for col in data.columns:
                if col in ['start', 'stop']:
                    if pd.api.types.is_numeric_dtype(data[col]):
                        cols_to_convert.add(col)
            
            if not cols_to_convert:
                return data

            primary_id = next((col for col in id_columns if col in data.columns), None)
            if primary_id is None:
                raise ValueError(
                    "AUMC time alignment requires an admission identifier"
                )
            source_contains_admission_origin = "admittedat" in data.columns
            if data.empty:
                # No rows has nothing to align: an empty result, not a failed
                # alignment (a one-stay weight load whose stay has no weight
                # row is a genuine absence of evidence).
                return data.drop(
                    columns=["admittedat", "dischargedat"], errors="ignore"
                )
            if source_contains_admission_origin:
                # Admission/outcome concepts are loaded from the admissions
                # table itself.  Re-merging the same column would create
                # admittedat_x/admittedat_y and leave no canonical origin.
                frame = data.copy()
                own_origin = pd.to_numeric(frame["admittedat"], errors="coerce")
                if own_origin.isna().any():
                    # A static concept concatenates admissions rows (which
                    # carry admittedat) with timed rows of another table
                    # (AUMC weight: weightgroup, then measured numericitems
                    # weights).  The timed rows take their origin from the
                    # admissions table like any timed source.  Inferring it
                    # from the frame made the result depend on which stays
                    # shared the frame: a stay alone in a per-kg rate batch
                    # with measured weight only had no origin at all.
                    origins = frame[[primary_id]].merge(
                        self._aumc_admission_times(data_source, primary_id),
                        on=primary_id,
                        how="left",
                        validate="many_to_one",
                    )
                    frame["admittedat"] = own_origin.where(
                        own_origin.notna(), origins["admittedat"].to_numpy()
                    )
                    own_discharge = (
                        pd.to_numeric(frame["dischargedat"], errors="coerce")
                        if "dischargedat" in frame.columns
                        else pd.Series(np.nan, index=frame.index)
                    )
                    frame["dischargedat"] = own_discharge.where(
                        own_origin.notna(),
                        pd.to_numeric(
                            origins["dischargedat"], errors="coerce"
                        ).to_numpy(),
                    )
            else:
                frame = data.merge(
                    self._aumc_admission_times(data_source, primary_id),
                    on=primary_id,
                    how="left",
                    validate="many_to_one",
                )

            admittedat = pd.to_numeric(frame["admittedat"], errors="coerce")
            if admittedat.notna().sum() == 0:
                raise ValueError(
                    "AUMC time alignment found no usable admissions.admittedat"
                )
            # ICUDataSource normalises AUMC timestamp columns from raw
            # milliseconds to minutes.  Accept raw milliseconds as a defensive
            # fallback for custom datasource implementations.
            admittedat_scale = _AUMC_LOADED_UNITS_PER_HOUR
            for col in cols_to_convert:
                if col in frame.columns and pd.api.types.is_numeric_dtype(frame[col]):
                    # Source columns reach this layer as absolute minutes.
                    # Subtract on the source clock before scaling.  Dividing
                    # two large absolute offsets separately can turn an exact
                    # integer hour into e.g. 634.9999999999999, which floors to
                    # the preceding ICU hour at a clinical window boundary.
                    frame[col] = (
                        pd.to_numeric(frame[col], errors="coerce") - admittedat
                    ) / admittedat_scale
            if (
                not source_contains_admission_origin
                and index_column
                and index_column in frame.columns
            ):
                from ..utils.time_units import (
                    ICU_TIME_FALLBACK_LIMIT_HOURS,
                    ICU_TIME_POST_DISCHARGE_HOURS,
                    ICU_TIME_PRE_ADMISSION_HOURS,
                )

                event_hours = pd.to_numeric(
                    frame[index_column], errors="coerce"
                )
                upper_hours = _aumc_episode_upper_hours(
                    admittedat,
                    frame["dischargedat"]
                    if "dischargedat" in frame.columns
                    else pd.Series(np.nan, index=frame.index),
                    scale=admittedat_scale,
                    post_discharge_hours=ICU_TIME_POST_DISCHARGE_HOURS,
                    fallback_hours=ICU_TIME_FALLBACK_LIMIT_HOURS,
                )
                allowed_pre_hours = (
                    float(pre_admission_hours)
                    if pre_admission_hours is not None
                    else float(ICU_TIME_PRE_ADMISSION_HOURS)
                )
                if not np.isfinite(allowed_pre_hours) or allowed_pre_hours < 0:
                    raise ValueError(
                        "pre_admission_hours must be a finite non-negative number"
                    )
                invalid_time = clip_icu_episode & event_hours.notna() & (
                    (event_hours < -allowed_pre_hours)
                    | ((event_hours > upper_hours) & (not keep_post_discharge))
                )
                excluded = int(invalid_time.sum())
                if excluded:
                    logger.warning(
                        "dropping %d AUMC row(s) outside the ICU episode "
                        "(%gh pre-ICU history; 24h post-discharge allowance)",
                        excluded,
                        allowed_pre_hours,
                    )
                    frame = frame.loc[~invalid_time].copy()
            origin_columns = ["admittedat"]
            if "dischargedat" not in cols_to_convert:
                origin_columns.append("dischargedat")
            data = frame.drop(columns=origin_columns, errors="ignore")

            _normalize_duration_to_hours(data)
            return data
        
        if db_name in {'sic', 'sic_demo'}:
            # SICdb raw Offset is in seconds from the primary PDMS admission;
            # cases.ICUOffset is the ICU-admission origin. DuckDB bucket loaders
            # already publish ICU-relative ``charttime`` hours. This fallback
            # handles raw second-valued callback paths and subtracts the same
            # official origin before scaling.
            
            cols_to_convert = set()
            if index_column and index_column in data.columns:
                cols_to_convert.add(index_column)
            
            if time_columns:
                for col in time_columns:
                    if col and col in data.columns:
                        if not col.endswith('_dur'):
                            cols_to_convert.add(col)
            
            for col in data.columns:
                if col in ['start', 'stop']:
                    if pd.api.types.is_numeric_dtype(data[col]):
                        cols_to_convert.add(col)

            second_valued_cols = []
            for col in cols_to_convert:
                if data.attrs.get("easyicu_time_columns", {}).get(col) == "icu_relative_hours":
                    continue
                # Only SICdb's named raw offsets are seconds. The unit is
                # declared by the column, never inferred from the values: a
                # former ``|max| > 5000`` rule rescaled a whole frame of
                # ICU-relative hours by 1/3600 when one record in the batch lay
                # more than 5,000 h from admission, so the result depended on
                # which stays shared the batch (lead-r13 G1 preflight, RASS).
                if col in _SIC_RAW_SECOND_COLUMNS and pd.api.types.is_numeric_dtype(data[col]):
                    second_valued_cols.append(col)

            if second_valued_cols:
                primary_id = next(
                    (column for column in id_columns if column in data.columns),
                    None,
                )
                if primary_id is None:
                    raise ValueError(
                        "SICdb raw time alignment requires a CaseID column"
                    )
                if "ICUOffset" in data.columns:
                    frame = data.copy()
                else:
                    try:
                        cases = data_source.load_table(
                            "cases",
                            columns=[primary_id, "ICUOffset"],
                            verbose=False,
                        )
                        cases_df = cases.data if hasattr(cases, "data") else cases
                        origins = (
                            cases_df[[primary_id, "ICUOffset"]]
                            .drop_duplicates(subset=[primary_id], keep="last")
                        )
                        frame = data.merge(
                            origins,
                            on=primary_id,
                            how="left",
                            validate="many_to_one",
                        )
                    except TYPED_VALUE_FAILURES:
                        raise  # a typed failure keeps its type (D10D)
                    except Exception as exc:
                        raise ValueError(
                            "SICdb raw time alignment requires cases.ICUOffset"
                        ) from exc
                origin = pd.to_numeric(frame["ICUOffset"], errors="coerce")
                if origin.notna().sum() == 0:
                    raise ValueError(
                        "SICdb raw time alignment found no usable cases.ICUOffset"
                    )
                for col in second_valued_cols:
                    frame[col] = (
                        pd.to_numeric(frame[col], errors="coerce") - origin
                    ) / 3600.0
                frame.attrs.update(data.attrs)
                frame.attrs["easyicu_time_columns"] = {**data.attrs.get("easyicu_time_columns", {}), **dict.fromkeys(second_valued_cols, "icu_relative_hours")}
                data = frame.drop(columns=[] if index_column == "ICUOffset" else ["ICUOffset"], errors="ignore")

            # SIC interval tables (notably data_range for mech_vent) produce
            # dur_var in seconds.  It is an interval, not an absolute offset,
            # so it deliberately stays out of the magnitude-based conversion
            # above.  Convert an undeclared producer duration exactly once and
            # declare the resulting unit before the generic duration gate.
            if (
                "dur_var" in data.columns
                and pd.api.types.is_numeric_dtype(data["dur_var"])
                and not dur_unit
            ):
                data["dur_var"] = (
                    pd.to_numeric(data["dur_var"], errors="coerce") / 3600.0
                )
                set_dur_var_unit(data, UNIT_HOURS)
                dur_unit = UNIT_HOURS

            _normalize_duration_to_hours(data)
            if index_column and index_column in data.columns:
                from ..utils.time_units import (
                    ICU_TIME_FALLBACK_LIMIT_HOURS,
                    ICU_TIME_POST_DISCHARGE_HOURS,
                    ICU_TIME_PRE_ADMISSION_HOURS,
                )

                event_hours = pd.to_numeric(
                    data[index_column], errors="coerce"
                )
                primary_id = next(
                    (column for column in id_columns if column in data.columns),
                    None,
                )
                if primary_id is None:
                    raise ValueError(
                        "SICdb episode-bound validation requires a CaseID column"
                    )
                if {"ICUOffset", "TimeOfStay"}.issubset(data.columns):
                    bounds = data[[primary_id, "ICUOffset", "TimeOfStay"]].copy()
                else:
                    try:
                        cases = data_source.load_table(
                            "cases",
                            columns=[primary_id, "ICUOffset", "TimeOfStay"],
                            verbose=False,
                        )
                        cases_df = cases.data if hasattr(cases, "data") else cases
                        bounds = cases_df[
                            [primary_id, "ICUOffset", "TimeOfStay"]
                        ].copy()
                    except TYPED_VALUE_FAILURES:
                        raise  # a typed failure keeps its type (D10D)
                    except Exception as exc:
                        raise ValueError(
                            "SICdb episode-bound validation requires "
                            "cases.ICUOffset and cases.TimeOfStay"
                        ) from exc
                upper_by_id = _sic_episode_upper_by_stay(
                    bounds,
                    stay_column=primary_id,
                    post_discharge_hours=ICU_TIME_POST_DISCHARGE_HOURS,
                    fallback_hours=ICU_TIME_FALLBACK_LIMIT_HOURS,
                )
                upper_hours = data[primary_id].map(upper_by_id).fillna(
                    ICU_TIME_FALLBACK_LIMIT_HOURS
                )
                allowed_pre_hours = (
                    float(pre_admission_hours)
                    if pre_admission_hours is not None
                    else float(ICU_TIME_PRE_ADMISSION_HOURS)
                )
                if not np.isfinite(allowed_pre_hours) or allowed_pre_hours < 0:
                    raise ValueError(
                        "pre_admission_hours must be a finite non-negative number"
                    )
                invalid_time = clip_icu_episode & event_hours.notna() & (
                    (event_hours < -allowed_pre_hours)
                    | ((event_hours > upper_hours) & (not keep_post_discharge))
                )
                excluded = int(invalid_time.sum())
                if excluded:
                    logger.warning(
                        "dropping %d SIC row(s) outside the ICU episode "
                        "(%gh pre-ICU history; 24h post-discharge allowance)",
                        excluded,
                        allowed_pre_hours,
                    )
                    data = data.loc[~invalid_time].copy()
            return data

        if db_name == 'hirid':
            # HiRID has no MIMIC-style ``icustays`` table. Its declared ICU
            # identity and admission clock live in ``general`` as
            # patientid/admissiontime. Observation and medication loaders
            # normally reach this layer with an already-relative numeric
            # index; demographics loaded from ``general`` retain the absolute
            # admission timestamp and therefore need an explicit zero-hour
            # alignment against that same declared origin.
            if data.empty or not index_column or index_column not in data.columns:
                return data

            def _quarantine_hirid_time(frame: pd.DataFrame) -> pd.DataFrame:
                from ..utils.time_units import (
                    ICU_TIME_FALLBACK_LIMIT_HOURS,
                    ICU_TIME_PRE_ADMISSION_HOURS,
                )

                event_hours = pd.to_numeric(frame[index_column], errors="coerce")
                allowed_pre_hours = (
                    float(pre_admission_hours)
                    if pre_admission_hours is not None
                    else float(ICU_TIME_PRE_ADMISSION_HOURS)
                )
                if not np.isfinite(allowed_pre_hours) or allowed_pre_hours < 0:
                    raise ValueError(
                        "pre_admission_hours must be a finite non-negative number"
                    )
                invalid_time = clip_icu_episode & event_hours.notna() & (
                    (event_hours < -allowed_pre_hours)
                    | (event_hours > ICU_TIME_FALLBACK_LIMIT_HOURS)
                )
                excluded = int(invalid_time.sum())
                if excluded:
                    logger.warning(
                        "dropping %d HiRID row(s) outside the declared pre-ICU "
                        "window or 366-day source-time sanity bound",
                        excluded,
                    )
                return frame.loc[~invalid_time].copy()

            if pd.api.types.is_timedelta64_dtype(data[index_column]):
                data[index_column] = (
                    data[index_column].dt.total_seconds() / 3600.0
                )
                _normalize_duration_to_hours(data)
                return _quarantine_hirid_time(data)

            if pd.api.types.is_numeric_dtype(data[index_column]):
                _normalize_duration_to_hours(data)
                return _quarantine_hirid_time(data)

            primary_id = next(
                (column for column in id_columns if column in data.columns),
                None,
            )
            icustay_cfg = data_source.config.id_configs.get('icustay')
            if (
                primary_id is None
                or icustay_cfg is None
                or not icustay_cfg.table
                or not icustay_cfg.start
            ):
                raise ConceptError(
                    "HiRID time alignment requires a declared ICU identifier, "
                    "origin table, and admission-time column"
                )

            origin_col = icustay_cfg.start
            frame = data.copy()
            if origin_col not in frame.columns:
                try:
                    origin_table = data_source.load_table(
                        icustay_cfg.table,
                        columns=[primary_id, origin_col],
                        verbose=False,
                    )
                    origin_frame = (
                        origin_table.data
                        if hasattr(origin_table, 'data')
                        else origin_table
                    )
                    origin_frame = (
                        origin_frame[[primary_id, origin_col]]
                        .drop_duplicates(subset=[primary_id], keep='last')
                    )
                    frame = frame.merge(
                        origin_frame,
                        on=primary_id,
                        how='left',
                        validate='many_to_one',
                    )
                except TYPED_VALUE_FAILURES:
                    raise  # a typed failure keeps its type (D10D)
                except Exception as exc:
                    raise ConceptError(
                        "HiRID time alignment failed while loading its "
                        f"declared origin {icustay_cfg.table}.{origin_col}: "
                        f"{exc!r}"
                    ) from exc

            origin = pd.to_datetime(frame[origin_col], errors='coerce', utc=True)
            if origin.notna().sum() == 0:
                raise ConceptError(
                    "HiRID time alignment found no usable admissiontime values"
                )
            origin = origin.dt.tz_localize(None)

            cols_to_convert = {index_column}
            if time_columns:
                cols_to_convert.update(
                    column
                    for column in time_columns
                    if column and column in frame.columns
                )
            cols_to_convert.update(
                column
                for column in frame.columns
                if column not in {origin_col, primary_id}
                and pd.api.types.is_datetime64_any_dtype(frame[column])
            )
            for column in cols_to_convert:
                values = pd.to_datetime(frame[column], errors='coerce', utc=True)
                values = values.dt.tz_localize(None)
                minutes = np.floor(
                    (values - origin).dt.total_seconds() / 60.0
                )
                frame[column] = minutes / 60.0

            if index_column != origin_col:
                frame = frame.drop(columns=[origin_col])
            _normalize_duration_to_hours(frame)
            return _quarantine_hirid_time(frame)
        
        # Early return checks (no verbose output for performance)
        if data.empty or not index_column or index_column not in data.columns:
            return data
        
        # Get the primary ID column (usually stay_id for MIMIC-IV)
        if not id_columns:
            return data
        
        primary_id = id_columns[0]
        if primary_id not in data.columns:
            return data

        # Identity-level concepts (for example MIMIC-IV admission weight)
        # use their identifier as ``index_column`` because ``id_tbl`` has no
        # clinical time axis.  Treating that numeric identifier as relative
        # hours makes the ICU-episode quarantine drop every row (for example,
        # a large stay identifier looks like an event millions of hours after ICU
        # admission).  There is no timestamp to align or bound on this path.
        if index_column in id_columns:
            return data

        # ``intime`` joined below is an alignment helper, not concept output;
        # every return path drops it unless the caller supplied it.
        intime_is_helper = 'intime' not in data.columns
        
        # Resolve the stay key and origin table from the profile. Legacy
        # MIMIC defaults remain as fallbacks, while community databases can
        # retain their native encounter identifiers.
        id_configs = getattr(data_source.config, 'id_configs', {})
        icustay_cfg = id_configs.get('icustay')
        db_stay_id_col = (
            icustay_cfg.id
            if icustay_cfg is not None and icustay_cfg.id
            else ('icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id')
        )
        stay_origin_table = (
            icustay_cfg.table
            if icustay_cfg is not None and icustay_cfg.table
            else 'icustays'
        )
        
        # 特殊处理：如果primary_id不是stay_id/icustay_id，需要先join icustays获取
        # 这对于labevents（使用subject_id）很重要
        if primary_id != db_stay_id_col and db_stay_id_col not in data.columns:
            try:
                # Use cached icustays table if available
                cache_key = f"{primary_id}_{db_stay_id_col}_intime_{db_name}"
                
                # 确定要加载的列
                cols_to_load = [primary_id, 'intime']
                if primary_id != db_stay_id_col:
                    cols_to_load.append(db_stay_id_col)
                
                if self._icustays_cache is None or cache_key not in str(self._icustays_cache.columns.tolist()):
                    icustays_temp = data_source.load_table(stay_origin_table, columns=cols_to_load, verbose=False)
                    if hasattr(icustays_temp, 'data'):
                        icustays_temp_df = icustays_temp.data
                    else:
                        icustays_temp_df = icustays_temp
                    
                    # 确保intime是tz-naive datetime
                    if pd.api.types.is_datetime64_any_dtype(icustays_temp_df['intime']):
                        if hasattr(icustays_temp_df['intime'].dt, 'tz') and icustays_temp_df['intime'].dt.tz is not None:
                            icustays_temp_df['intime'] = icustays_temp_df['intime'].dt.tz_localize(None)
                    
                    # Cache the table
                    self._icustays_cache = icustays_temp_df
                else:
                    icustays_temp_df = self._icustays_cache
                
                # Join获取stay_id/icustay_id和intime
                merge_cols = [c for c in [primary_id, db_stay_id_col, 'intime'] if c in icustays_temp_df.columns]
                merge_cols = list(set(merge_cols))  # 去重
                data = data.merge(icustays_temp_df[merge_cols], on=primary_id, how='left')
                
                # 更新primary_id为数据库特定的stay_id列
                if db_stay_id_col in data.columns:
                    primary_id = db_stay_id_col
                # 已经有intime了，后面不需要再加载
            except TYPED_VALUE_FAILURES:
                raise
            except Exception as exc:
                if (
                    pd.api.types.is_numeric_dtype(data[index_column])
                    or pd.api.types.is_timedelta64_dtype(data[index_column])
                ):
                    # The index already carries relative time (hours or a
                    # duration); the optional stay-level mapping is not
                    # required to keep it that way.
                    return data
                raise ConceptError(
                    "time alignment to ICU admission failed while resolving "
                    "stay-level identifiers and admission times for index "
                    f"column {index_column!r}: {exc!r}; refusing to return "
                    "unaligned absolute timestamps"
                ) from exc
        
        # 🔧 FIX: 如果 primary_id 就是 icustay_id（MIMIC-III chartevents），
        # 仍然需要加载 intime 进行时间转换
        if primary_id == db_stay_id_col and 'intime' not in data.columns:
            try:
                # 加载 icustays 获取 intime
                if self._icustays_cache is not None and 'intime' in self._icustays_cache.columns and primary_id in self._icustays_cache.columns:
                    icustays_temp_df = self._icustays_cache
                else:
                    icustays_temp = data_source.load_table(stay_origin_table, columns=[primary_id, 'intime', 'outtime', 'los'], verbose=False)
                    if hasattr(icustays_temp, 'data'):
                        icustays_temp_df = icustays_temp.data
                    else:
                        icustays_temp_df = icustays_temp
                    
                    # 确保intime是tz-naive datetime
                    if pd.api.types.is_datetime64_any_dtype(icustays_temp_df['intime']):
                        if hasattr(icustays_temp_df['intime'].dt, 'tz') and icustays_temp_df['intime'].dt.tz is not None:
                            icustays_temp_df['intime'] = icustays_temp_df['intime'].dt.tz_localize(None)
                    
                    self._icustays_cache = icustays_temp_df
                
                # 只合并 intime 列（保持既有输出 schema；outtime/los 只读
                # icustays 缓存供 producer 层截断，不并入 frame）。
                data = data.merge(icustays_temp_df[[primary_id, 'intime']], on=primary_id, how='left')
            except TYPED_VALUE_FAILURES:
                raise
            except Exception as exc:
                if (
                    pd.api.types.is_numeric_dtype(data[index_column])
                    or pd.api.types.is_timedelta64_dtype(data[index_column])
                ):
                    # The index already carries relative time (hours or a
                    # duration); the admission-time merge is not needed, but
                    # the episode clip below still is: it reads its own stay
                    # bounds and fails typed when they cannot be read.
                    pass
                else:
                    raise ConceptError(
                        "time alignment to ICU admission failed while loading or "
                        "merging admission times for index column "
                        f"{index_column!r}: {exc!r}; refusing to return "
                        "unaligned absolute timestamps"
                    ) from exc
        
        # Durations already describe a relative axis. Converting them through
        # pd.to_datetime destroys valid values; join identifiers as above, then
        # enter the existing relative-hours path without subtracting admission.
        is_timedelta = pd.api.types.is_timedelta64_dtype(data[index_column])
        keep_timedelta = preserve_relative_timedelta and is_timedelta
        if is_timedelta and not keep_timedelta:
            data[index_column] = data[index_column].dt.total_seconds() / 3600.0

        # 🔧 FIX Bug 32: Handle dtype=object time column from multi-source concat.
        # When DuckDB returns float64 (relative hours) for one source and another source
        # contributes datetime64 values, pd.concat produces dtype=object. Without this,
        # is_numeric_dtype fails and the datetime path reinterprets float hours as
        # nanosecond Unix timestamps (e.g., 38.0 → 1970-01-01), corrupting ALL rows
        # to the same time value, which change_interval then collapses to 1 row.
        # Example: MIIV o2sat — chartevents (DuckDB float64) + labevents (datetime64)
        if data[index_column].dtype == 'object':
            original_vals = data[index_column].copy()
            numeric_vals = pd.to_numeric(original_vals, errors='coerce')
            datetime_mask = numeric_vals.isna() & original_vals.notna()
            
            if datetime_mask.any() and 'intime' in data.columns:
                # Convert datetime remnants to relative hours using already-available intime
                dt_vals = pd.to_datetime(original_vals[datetime_mask], errors='coerce')
                if dt_vals.notna().any():
                    intime = pd.to_datetime(data.loc[datetime_mask, 'intime'], errors='coerce')
                    if hasattr(intime.dt, 'tz') and intime.dt.tz is not None:
                        intime = intime.dt.tz_localize(None)
                    if hasattr(dt_vals.dt, 'tz') and dt_vals.dt.tz is not None:
                        dt_vals = dt_vals.dt.tz_localize(None)
                    numeric_vals.loc[datetime_mask] = (dt_vals - intime).dt.total_seconds() / 3600.0
            
            data[index_column] = numeric_vals
        
        # If the time column is already numeric (relative hours), nothing to do.
        # 2026-05-19 perf fix: the previous code did a load + datetime
        # reparse + merge + drop on every call, even when:
        #   (a) the icustays cache was warm (intime / outtime already
        #       datetime64[ns]), and
        #   (b) the only consumer of icu_len had been commented out
        #       (the result was computed and immediately discarded).
        # Profiling miiv full-cohort SOFA showed pd.to_datetime alone
        # eating 28s, with cumulative `_align_time_to_admission` at 27s,
        # so a no-op fast path is a big win. The episode clip below reads
        # its stay bounds from the window owner's own cache.
        if keep_timedelta or pd.api.types.is_numeric_dtype(data[index_column]):
            _normalize_duration_to_hours(data)
            # 2026-09-18 v6: restore the MIMIC-family ICU-episode bound at
            # the producer layer (AUMC precedent in this same function). The
            # numeric fast path used to return here with no window check at
            # all: MIMIC hospital tables are stay-mapped by rolling join, so
            # one ICU stay can attract years of cross-admission events (miiv
            # two stays reached -52,588..+52,711 h in staging
            # and their hourly SOFA grids tripped the sep3 replay bound).
            # The native-v2 publisher enforces the same window, so pre-clipped
            # staging stays publication-identical while downstream grids stay
            # bounded. Phenotype lookbacks (e.g. kdigo 168 h) arrive via
            # pre_admission_hours and are honoured. Vectorized map/filter
            # only: no per-row datetime parsing on this hot path.
            if db_name in ("mimic", "miiv") or db_name.startswith("mimic"):
                from ..utils.time_units import (
                    ICU_TIME_FALLBACK_LIMIT_HOURS,
                    ICU_TIME_POST_DISCHARGE_HOURS,
                    ICU_TIME_PRE_ADMISSION_HOURS,
                )

                allowed_pre_hours = (
                    float(pre_admission_hours)
                    if pre_admission_hours is not None
                    else float(ICU_TIME_PRE_ADMISSION_HOURS)
                )
                if not np.isfinite(allowed_pre_hours) or allowed_pre_hours < 0:
                    raise ValueError(
                        "pre_admission_hours must be a finite non-negative number"
                    )
                stay_col = (
                    db_stay_id_col
                    if db_stay_id_col in data.columns
                    else (primary_id if primary_id in data.columns else None)
                )
                if stay_col is not None:
                    # The window owner reads the stay bounds itself; the
                    # shared icustays cache may hold only intime, which
                    # silently widened this clip to the 366-day fallback.
                    window = self._icu_episode_window(
                        data_source,
                        stay_column=stay_col,
                        pre_admission_hours=allowed_pre_hours,
                        keep_post_discharge=keep_post_discharge,
                    )
                    event_hours = (
                        data[index_column].dt.total_seconds() / 3600.0
                        if keep_timedelta
                        else pd.to_numeric(data[index_column], errors="coerce")
                    )
                    event_hours.index = data.index
                    upper_hours = window.upper_for(data[stay_col])
                    data = data if not clip_icu_episode else _quarantine_rows_outside_icu_episode(
                        data,
                        event_hours=event_hours,
                        upper_hours=upper_hours,
                        allowed_pre_hours=allowed_pre_hours,
                        db_label="MIMIC",
                        keep_post_discharge=keep_post_discharge,
                    )
            # Normalise dur_var to hours so the index and the duration share a
            # unit. Which conversion applies depends on what the producer
            # declared — hirid_vent emits minutes, ts_to_win_tbl on a numeric
            # index already emits hours, and blindly dividing both by 60 made
            # the second case 60x too short.
            _normalize_duration_to_hours(data)
            if intime_is_helper and 'intime' in data.columns:
                data = data.drop(columns=['intime'])
            return data
        
        # 检查时间列是否是有效的datetime类型
        if not pd.api.types.is_datetime64_any_dtype(data[index_column]):
            # 如果不是datetime也不是numeric，尝试转换为datetime
            try:
                data[index_column] = pd.to_datetime(data[index_column], errors='coerce', utc=True).dt.tz_localize(None)
            except Exception as e:
                logger.warning(f"Cannot convert time column {index_column} to datetime: {e}")
                return data
        
        try:
            # 如果已经有intime列（从前面的join得到），直接使用，不需要再次加载
            if 'intime' not in data.columns:
                # Use cached icustays if available
                if self._icustays_cache is not None and all(c in self._icustays_cache.columns for c in [primary_id, 'intime', 'outtime', 'los']):
                    icustays_df = self._icustays_cache.copy()
                else:
                    # Load icustays table to get admission times
                    icustays_table = data_source.load_table(stay_origin_table, columns=[primary_id, 'intime', 'outtime', 'los'], verbose=False)
                    if hasattr(icustays_table, 'data'):
                        icustays_df = icustays_table.data
                    else:
                        icustays_df = icustays_table
                        # Cache it
                        self._icustays_cache = icustays_df.copy()
                
                if 'intime' not in icustays_df.columns:
                    # No admission time available: alignment cannot be
                    # completed, and an unaligned absolute timestamp would
                    # masquerade as relative hours downstream.
                    raise ConceptError(
                        "icustays table has no 'intime' column; cannot align "
                        f"{index_column!r} to ICU admission"
                    )
                
                # Merge with admission times
                admission_times = icustays_df[[primary_id, 'intime', 'outtime', 'los'] if 'los' in icustays_df.columns else [primary_id, 'intime', 'outtime']].copy()
                # 移除时区信息以避免时区不一致错误
                admission_times['intime'] = pd.to_datetime(admission_times['intime'], errors='coerce', utc=True).dt.tz_localize(None)
                if 'outtime' in admission_times.columns:
                    admission_times['outtime'] = pd.to_datetime(admission_times['outtime'], errors='coerce', utc=True).dt.tz_localize(None)
                # 如果outtime缺失，使用los推断
                if 'los' in admission_times.columns:
                    los_hours = pd.to_numeric(admission_times['los'], errors='coerce') * 24.0
                    admission_times['outtime_fallback'] = admission_times['intime'] + pd.to_timedelta(los_hours, unit='h')
                    if 'outtime' in admission_times.columns:
                        admission_times['outtime'] = admission_times['outtime'].fillna(admission_times['outtime_fallback'])
                    else:
                        admission_times['outtime'] = admission_times['outtime_fallback']
                    admission_times = admission_times.drop(columns=[c for c in ['los','outtime_fallback'] if c in admission_times.columns])
                
                # Merge with data
                data = data.merge(admission_times, on=primary_id, how='left')
            else:
                # 确保intime是tz-naive datetime
                if pd.api.types.is_datetime64_any_dtype(data['intime']):
                    if hasattr(data['intime'].dt, 'tz') and data['intime'].dt.tz is not None:
                        data['intime'] = data['intime'].dt.tz_localize(None)
            # 若存在outtime，亦规范化
            if 'outtime' in data.columns and pd.api.types.is_datetime64_any_dtype(data['outtime']):
                if hasattr(data['outtime'].dt, 'tz') and data['outtime'].dt.tz is not None:
                    data['outtime'] = data['outtime'].dt.tz_localize(None)
            
            # 确保时间列是datetime类型（如果不是，移除时区信息）
            if pd.api.types.is_datetime64_any_dtype(data[index_column]):
                if hasattr(data[index_column].dt, 'tz') and data[index_column].dt.tz is not None:
                    data[index_column] = data[index_column].dt.tz_localize(None)
            else:
                # 如果仍然不是datetime，尝试转换
                data[index_column] = pd.to_datetime(data[index_column], errors='coerce', utc=True).dt.tz_localize(None)
            
            # 关键修复：R ricu 不过滤超出 ICU 时间窗口的数据
            # R ricu 保留所有数据点，包括：
            # 1. 入 ICU 前的数据（负时间）
            # 2. 出 ICU 后的数据（超过 outtime）
            # 这是因为临床数据可能在 ICU 入住前后测量，但仍然与 ICU 住院相关
            # 例如：实验室检验、生命体征等可能在入ICU前或转出后记录
            
            # Exact ICU-relative hours, including negative pre-admission time.
            time_diff = data[index_column] - data['intime']
            # Exact relative time; rounding before interval arithmetic loses overlap.
            minutes = time_diff.dt.total_seconds() / 60.0
            hours = minutes / 60.0
            
            data[index_column] = hours
            
            # 🔧 CRITICAL FIX: Also convert ALL other datetime columns to relative hours
            # This fixes the norepi_rate issue where starttime was float but endtime was datetime,
            # causing expand() to generate 30 million invalid rows
            # Common time columns that need conversion: endtime, stop_var, stoptime, etc.
            time_related_cols = [col for col in data.columns 
                                if col not in [index_column, 'intime', 'outtime', primary_id] 
                                and pd.api.types.is_datetime64_any_dtype(data[col])]
            
            for time_col in time_related_cols:
                # Remove timezone if present
                if hasattr(data[time_col].dt, 'tz') and data[time_col].dt.tz is not None:
                    data[time_col] = data[time_col].dt.tz_localize(None)
                # Convert the other endpoint against the same exact origin.
                time_diff_col = data[time_col] - data['intime']
                minutes_col = time_diff_col.dt.total_seconds() / 60.0
                data[time_col] = minutes_col / 60.0
            
            _normalize_duration_to_hours(data)
            # 2026-09-18 v6: the absolute-timestamp path gets the same
            # producer-layer episode bound as the numeric fast path above.
            # R ricu keeps out-of-window points, but native-v2 staging must
            # not: publication clips them anyway, while unclipped hourly
            # grids (SOFA fill_gaps) expand across decades and trip the sep3
            # replay bound (two miiv stays). Per-row bounds come
            # from the merged admission times (outtime already carries the
            # los fallback there); the stay-keyed layout falls back to the
            # same icustays cache. Stays without any bound keep the 366-day
            # sanity fallback, matching publication.
            if db_name in ("mimic", "miiv") or db_name.startswith("mimic"):
                from ..utils.time_units import (
                    ICU_TIME_FALLBACK_LIMIT_HOURS,
                    ICU_TIME_POST_DISCHARGE_HOURS,
                    ICU_TIME_PRE_ADMISSION_HOURS,
                )

                allowed_pre_hours = (
                    float(pre_admission_hours)
                    if pre_admission_hours is not None
                    else float(ICU_TIME_PRE_ADMISSION_HOURS)
                )
                if not np.isfinite(allowed_pre_hours) or allowed_pre_hours < 0:
                    raise ValueError(
                        "pre_admission_hours must be a finite non-negative number"
                    )
                if "intime" in data.columns or "outtime" in data.columns:
                    if "outtime" in data.columns or "los" in data.columns:
                        upper_row = _mimic_episode_upper_for_rows(
                            data,
                            post_discharge_hours=float(
                                ICU_TIME_POST_DISCHARGE_HOURS
                            ),
                            fallback_hours=float(ICU_TIME_FALLBACK_LIMIT_HOURS),
                        )
                    else:
                        # stay 主键布局只合并 intime；episode 上界走同一份
                        # icustays 缓存（outtime/los 不并入 frame，保持既有
                        # 输出 schema）。
                        stay_col = (
                            db_stay_id_col
                            if db_stay_id_col in data.columns
                            else (
                                primary_id
                                if primary_id in data.columns
                                else None
                            )
                        )
                        cache = self._icustays_cache
                        if (
                            stay_col is not None
                            and cache is not None
                            and stay_col in cache.columns
                        ):
                            upper_by_stay = _mimic_episode_upper_by_stay(
                                cache,
                                stay_column=stay_col,
                                post_discharge_hours=float(
                                    ICU_TIME_POST_DISCHARGE_HOURS
                                ),
                                fallback_hours=float(
                                    ICU_TIME_FALLBACK_LIMIT_HOURS
                                ),
                            )
                            upper_row = (
                                pd.to_numeric(
                                    data[stay_col], errors="coerce"
                                )
                                .astype("Int64")
                                .map(upper_by_stay)
                                .fillna(float(ICU_TIME_FALLBACK_LIMIT_HOURS))
                            )
                        else:
                            upper_row = pd.Series(
                                float(ICU_TIME_FALLBACK_LIMIT_HOURS),
                                index=data.index,
                                dtype="float64",
                            )
                    upper_row.index = data.index
                    event_hours = pd.to_numeric(
                        data[index_column], errors="coerce"
                    )
                    event_hours.index = data.index
                    data = data if not clip_icu_episode else _quarantine_rows_outside_icu_episode(
                        data,
                        event_hours=event_hours,
                        upper_hours=upper_row,
                        allowed_pre_hours=allowed_pre_hours,
                        db_label="MIMIC",
                        keep_post_discharge=keep_post_discharge,
                    )

            _normalize_duration_to_hours(data)
            
            # Drop the temporary alignment columns
            drop_cols = ['intime']
            if 'outtime' in data.columns:
                drop_cols.append('outtime')
            data = data.drop(columns=drop_cols)
            if dur_unit and "dur_var" in data.columns:
                set_dur_var_unit(data, dur_unit)
            
        except ConceptError:
            raise
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            # Alignment is a data-semantics step, not best-effort: every
            # downstream consumer reads this index as relative hours, so
            # returning the frame with absolute timestamps still in place
            # would silently reinterpret them.  Fail through the
            # concept-layer error family instead (the same rationale
            # concept/errors.py documents for empty results).
            raise ConceptError(
                "time alignment to ICU admission failed for index column "
                f"{index_column!r} with id columns {id_columns!r}: "
                f"{exc!r}; refusing to return unaligned absolute timestamps"
            ) from exc
        
        return data

    def _load_recursive_concept(
        self,
        concept_name: str,
        definition: ConceptDefinition,
        data_source: ICUDataSource,
        *,
        aggregator: object,
        patient_ids: Optional[Iterable[object]],
        verbose: bool = True,
        interval: Optional[pd.Timedelta] = None,
        align_to_admission: bool = True,
        **kwargs,  # Additional parameters for callbacks
    ) -> ICUTable:
        if not definition.callback:
            raise NotImplementedError(
                f"Recursive concept '{concept_name}' requires a callback."
            )

        if definition.callback == "vent_ind" and interval is not None:
            hour = pd.Timedelta(hours=1)
            if pd.to_timedelta(interval) < hour and not minute_resolution_requested(kwargs, interval):
                interval = hour

        # Check for database-specific sub_concepts override
        db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
        sub_names = list(definition.sub_concepts)

        # DEBUG: Print database detection info
        if verbose and logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"🔍 Database-specific config check for concept '{concept_name}':")
            logger.debug(f"   db_name: '{db_name}'")
            logger.debug(f"   original sub_concepts: {sub_names}")
            logger.debug(f"   definition has sources: {hasattr(definition, 'sources')}")
            if hasattr(definition, 'sources'):
                logger.debug(f"   definition.sources: {definition.sources}")

        # Check if there's a database-specific configuration that overrides sub_concepts
        if db_name and hasattr(definition, 'sources') and db_name in definition.sources:
            db_sources = definition.sources[db_name]
            # db_sources is a list of ConceptSource objects, but concept-dict.
            if isinstance(db_sources, list):
                for db_source in db_sources:
                    if hasattr(db_source, '__dict__'):
                        # This is a ConceptSource object
                        db_source_dict = db_source.__dict__
                    else:
                        # This is already a dict
                        db_source_dict = db_source

                    if 'concepts' in db_source_dict:
                        # Use database-specific sub_concepts
                        sub_names = list(db_source_dict['concepts'])
                        if verbose and logger.isEnabledFor(logging.DEBUG):
                            logger.debug(f"🔄 Using {db_name}-specific sub_concepts for '{concept_name}': {sub_names}")
                        break
                    elif 'params' in db_source_dict and isinstance(db_source_dict['params'], dict) and 'concepts' in db_source_dict['params']:
                        # Use database-specific sub_concepts from params
                        sub_names = list(db_source_dict['params']['concepts'])
                        if verbose and logger.isEnabledFor(logging.DEBUG):
                            logger.debug(f"🔄 Using {db_name}-specific sub_concepts from params for '{concept_name}': {sub_names}")
                        break
            else:
                # db_sources is a dict (loaded from JSON)
                if 'concepts' in db_sources:
                    sub_names = list(db_sources['concepts'])
                    if verbose and logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"🔄 Using {db_name}-specific sub_concepts for '{concept_name}': {sub_names}")

        if not sub_names:
            raise ValueError(
                f"Recursive concept '{concept_name}' specifies no sub concepts."
            )

        agg_value = self._coerce_final_aggregator(aggregator)
        if agg_value in (None, "auto"):
            fallback_agg = definition.aggregate
            if fallback_agg is not None:
                agg_value = self._coerce_final_aggregator(fallback_agg)

        aggregate_mapping = self._build_sub_aggregate(definition.aggregate, sub_names)
        
        # 🔧 FIX 2024-12-16: vaso60 callback requires UNAGGREGATED rate data!
        # R ricu's vaso60 joins raw rate data to duration windows, then does its own
        # change_interval + aggregate("max"). If we pre-aggregate with median,
        # we lose the ability to get the correct max value for each hour.
        # 
        # Example: Patient has two rate records in hour 13: 1.0 and 2.0
        # - R ricu: vaso60 receives both → max(1.0, 2.0) = 2.0
        # - Pyricu (old): sub-concept aggregated first → median(1.0, 2.0) = 1.5 → vaso60 → 1.5
        #
        # Solution: For vaso60 callback, set aggregate=False for all sub-concepts
        # Range QC must also inspect each source value: an hourly median or
        # maximum can conceal a low tail before its quality flag is computed.
        if definition.callback in {"vaso60", "bounds_qc"}:
            aggregate_mapping = {name: False for name in sub_names}
        # Preserve native observations for rename-only callbacks without a
        # declared dependency grid or aggregation.
        if (
            interval is None
            and aggregator is False
            and definition.interval is None
            and aggregate_mapping is None
        ):
            if definition.callback in {
                "kdigo_creatinine_input",
                "kdigo_urine_input",
                "acute_rrt_input",
                "delirium_tx_alias",
            }:
                aggregate_mapping = False

        # Prepare kwargs for sub-concepts, allowing them to be optional
        sub_kwargs = {**kwargs, "_allow_missing_concept": True}
        clock_operands = _MIMIC_SOURCE_CLOCK_OPERANDS.get(str(db_name).removesuffix("_demo"))
        if not align_to_admission and clock_operands:
            if clock_operands.intersection(sub_names) or concept_name == "supp_o2":
                # Ventilation windows use admission-relative hours.
                admission_clock = concept_name in {"supp_o2", "vent_ind"}
                sub_kwargs["_recursive_source_clock"] = "admission" if admission_clock else True
        if concept_name == "kdigo_aki" and kwargs.get("rrt_definition") == "crrt_only":
            sub_kwargs["_scoped_kdigo_charts"] = True
        if definition.callback == "sofa_score":
            # Unknown respiratory assessments bound the full score's domain,
            # without contributing a respiratory score or truncating other organs.
            sub_kwargs['_preserve_sofa_score_grid'] = True
        contract_lookback = definition.pre_admission_lookback_hours
        if contract_lookback is not None:
            inherited_lookback = self._pre_admission_hours_from_kwargs(sub_kwargs)
            sub_kwargs['_pre_admission_hours'] = max(
                float(contract_lookback),
                inherited_lookback if inherited_lookback is not None else 0.0,
            )
        
        # 🔧 FIX: Use concept's own interval (like R ricu's coalesce(x[["interval"]], interval))
        # This is critical for vaso60-type concepts where interval="00:01:00" (1 minute)
        # ensures rate data is loaded at fine granularity before being aggregated by callback
        sub_interval = definition.interval if definition.interval is not None else interval
        if (
            definition.callback == "susp_inf"
            and db_name in {"miiv", "miiv_demo"}
            and sub_interval is None
            and aggregator is False
        ):
            # The registered dependency reducers would imply an hourly grid.
            # Pair the MIMIC-IV antibiotic and culture events on their native clocks.
            aggregate_mapping = False
        native_pressure = sub_interval is None and definition.callback in {
            "diastolic_shock_index",
            "modified_shock_index",
            "pulse_pressure",
            "shock_index",
        }
        if native_pressure:
            sub_kwargs["_native_source_channel"] = True

        # 🔥 CRITICAL: 内部递归调用必须使用 r_compatible=False
        # 否则会返回 DataFrame 而不是 Dict[str, ICUTable]，导致后续处理失败
        # 🔥 优化：使用缓存以避免重复加载相同的子概念（如 fio2 被 pafi 和 safi 共享）
        # 缓存命中时会返回深拷贝，所以后续修改不会污染缓存
        if db_name == "miiv" and concept_name == "driving_pres_controlled":
            sub_names = []
            kwargs = {**kwargs, "_driving_pressure_align": align_to_admission}
        sub_tables = self.load_concepts(
            sub_names,
            data_source,
            merge=False,
            aggregate=False if native_pressure else aggregate_mapping,
            patient_ids=patient_ids,
            verbose=verbose,
            interval=sub_interval,  # Use concept's own interval (1min for vaso60 concepts)
            align_to_admission=align_to_admission,  # Pass align flag
            r_compatible=False,  # 🔥 内部调用必须返回 Dict[str, ICUTable]
            concept_workers=1,  # 🔧 子概念顺序加载，避免过度并行导致线程竞争
            # QC needs source observations even if a requested raw sibling
            # already cached its hourly median under the default cache key.
            _skip_concept_cache=definition.callback == "bounds_qc",
            **sub_kwargs,  # Pass kwargs with allow_missing flag
        )

        # 🔧 释放子概念加载过程中的碎片内存
        from ..runtime.memory_manager import release_memory
        release_memory()

        # 🔧 FIX 2026-03-10: Also handle WinTbl/TsTbl which don't inherit from ICUTable
        if isinstance(sub_tables, ICUTable) or (hasattr(sub_tables, 'data') and not isinstance(sub_tables, dict)):
            sub_tables = {sub_names[0]: sub_tables}
        rrt = sub_tables.get("acute_rrt_input")
        if rrt is not None and kwargs.get("rrt_definition") == "crrt_only":
            rrt.data.attrs["crrt_only"] = True

        if native_pressure:
            # Reduce coincident readings before the callback joins the operands.
            from ..io.ts_utils import aggregate_data

            for name, table in sub_tables.items():
                if not table.data.empty:
                    # Sibling callbacks can use different reducers on the same operand.
                    reduced = copy.copy(table)
                    reduced.data = aggregate_data(
                        table.data,
                        [*table.id_columns, table.index_column],
                        aggregate_mapping[name],
                        name,
                    )
                    reduced.unit_column = None
                    sub_tables[name] = reduced

        # Standardize time column names for eICU BEFORE passing to callbacks
        # eICU uses different time column names (labresultoffset, observationoffset, etc.)
        # Rename them to a standard name 'charttime' to enable merging across concepts
        db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else ''
        if db_name in ['eicu', 'eicu_demo']:
            # All possible eICU time offset columns
            eicu_time_cols = [
                'labresultoffset', 'observationoffset', 'nursecharting_offset', 
                'respiratorycharting_offset', 'intakeoutput_offset', 'respchartoffset',
                'infusionoffset', 'drugstartoffset', 'drugstopoffset', 'drugorderoffset',
                'culturetakenoffset', 'cultureoffset'  # 添加微生物培养时间列
            ]
            
            standardized_sub_tables = {}
            for name, table in sub_tables.items():
                # 🔧 FIX 2026-03-10: Handle both ICUTable (.index_column) and WinTbl/TsTbl (.index_var)
                idx_col = getattr(table, 'index_column', None) or getattr(table, 'index_var', None)
                if idx_col:
                    # Check if this table uses an eICU-specific time column
                    if idx_col in eicu_time_cols and idx_col != 'charttime':
                        # Rename the column in the DataFrame
                        if idx_col in table.data.columns:
                            renamed_data = table.data.rename(columns={idx_col: 'charttime'})
                            # Create new ICUTable with updated index_column
                            table = ICUTable(
                                data=renamed_data,
                                id_columns=table.id_columns if hasattr(table, 'id_columns') else list(getattr(table, 'id_vars', [])),
                                index_column='charttime',  # Update metadata
                                value_column=getattr(table, 'value_column', None),
                                unit_column=getattr(table, 'unit_column', None),
                                time_columns=getattr(table, 'time_columns', []),
                            )
                standardized_sub_tables[name] = table
            sub_tables = standardized_sub_tables

        # Align WinTbl time columns BEFORE passing to callbacks
        # This ensures _merge_tables can properly merge WinTbl concepts with numeric time columns
        if align_to_admission:
            from ..table import WinTbl
            aligned_sub_tables = {}
            for name, table in sub_tables.items():
                if isinstance(table, WinTbl):
                    # WinTbl needs both index_var and dur_var aligned
                    idx_col = table.index_var
                    dur_col = table.dur_var
                    id_cols = table.id_vars
                    
                    if verbose and logger.isEnabledFor(logging.DEBUG):
                        logger.debug("   Aligning WinTbl '%s': index_var=%s, dur_var=%s", name, idx_col, dur_col)
                        if idx_col in table.data.columns:
                            logger.debug("      index_var type: %s", table.data[idx_col].dtype)
                        if dur_col and dur_col in table.data.columns:
                            logger.debug("      dur_var type: %s", table.data[dur_col].dtype)
                    
                    # Align index_var (start time) if it's datetime
                    if idx_col and idx_col in table.data.columns and pd.api.types.is_datetime64_any_dtype(table.data[idx_col]):
                        if verbose and logger.isEnabledFor(logging.DEBUG):
                            logger.debug("      ✅ Converted index_var from datetime to hours")
                        table.data = self._align_time_to_admission(
                            table.data,
                            data_source,
                            id_cols,
                            idx_col,
                            pre_admission_hours=(
                                self._pre_admission_hours_from_kwargs(sub_kwargs)
                            ),
                        )
                    
                    # Convert dur_var (duration) from timedelta to hours
                    if dur_col and dur_col in table.data.columns:
                        if pd.api.types.is_timedelta64_dtype(table.data[dur_col]):
                            if verbose and logger.isEnabledFor(logging.DEBUG):
                                logger.debug("      ✅ Converted dur_var from timedelta to hours")
                            table.data[dur_col] = table.data[dur_col].dt.total_seconds() / 3600.0
                        elif pd.api.types.is_datetime64_any_dtype(table.data[dur_col]):
                            # If dur_var is datetime (shouldn't happen), warn
                            logger.warning("WinTbl '%s': dur_var '%s' is of datetime type; expected timedelta", name, dur_col)
                
                aligned_sub_tables[name] = table
            sub_tables = aligned_sub_tables

        # 🔧 FIX 2025-01: Use passed interval parameter, falling back to definition.interval
        # This ensures user-specified interval (e.g., '1h') is passed to callbacks
        # instead of always using the concept's default interval (which may be '1min')
        effective_interval = interval if interval is not None else definition.interval
        
        # 🚀 优化：预缓存子概念的原始数据到 _raw_concept_cache
        # 这样回调函数中通过 get_raw_concept 可以直接命中缓存，避免重复加载
        # 特别适用于 vaso_ind, vent_ind 等需要原始时间数据的回调
        if effective_interval is not None:
            # 🔧 使用统一的 hash 函数
            patient_ids_hash = _compute_patient_ids_hash(patient_ids)
            
            # 将已加载的子概念数据缓存为原始数据
            with self._cache_lock:
                for sub_name, sub_table in sub_tables.items():
                    sub_agg = (aggregate_mapping or {}).get(sub_name, "auto")
                    if sub_agg in (None, "auto"):
                        sub_def = self.dictionary.get(sub_name)
                        if sub_def and sub_def.aggregate is not None:
                            sub_agg = sub_def.aggregate
                    self._store_raw_concept_cache(
                        sub_name,
                        patient_ids_hash,
                        sub_table,
                        aggregator=sub_agg,
                        store_legacy=False,
                        cache_scope=self._raw_cache_scope(sub_kwargs),
                        # The sub-table is on the grid it was loaded for; a
                        # raw request (get_raw_concept) must not take it.
                        grid=sub_interval,
                    )
        
        callback_kwargs = kwargs
        if (
            concept_name == "fluid_balance"
            and definition.callback == "fluid_balance_hourly"
        ):
            intake = sub_tables.get("total_input_ml")
            urine = sub_tables.get("urine")
            evaluated_empty = False
            if (
                intake is not None
                and not intake.data.empty
                and (urine is None or urine.data.empty)
            ):
                # An empty concept cache entry may have come from a missing source.
                availability = _AvailabilityLoadContext(str(db_name))
                urine = self._ensure_concept_loaded(
                    "urine",
                    data_source=data_source,
                    aggregators=aggregate_mapping or {},
                    patient_ids=patient_ids,
                    verbose=verbose,
                    interval=sub_interval,
                    align_to_admission=align_to_admission,
                    _skip_concept_cache=True,
                    availability_context=availability,
                    kwargs=sub_kwargs.copy(),
                )
                sub_tables["urine"] = urine
                receipt = table_availability(urine, "urine")
                evaluated_empty = (
                    receipt is not None
                    and receipt.reason == "data_missing"
                    and bool(receipt.sources_defined)
                    and not receipt.missing_tables
                )
            callback_kwargs = {**kwargs, "_evaluated_empty_urine": evaluated_empty}

        ctx = ConceptCallbackContext(
            concept_name=concept_name,
            target=definition.target,
            interval=effective_interval,
            resolver=self,
            data_source=data_source,
            patient_ids=patient_ids,
            kwargs=callback_kwargs,  # Pass kwargs to callback context
            component_interval=sub_interval,
            component_time_unit="min" if db_name in {"eicu", "eicu_demo"} and not align_to_admission else "h",
        )

        # Check for database-specific callback override
        callback_name = definition.callback

        # DEBUG: Print callback detection info
        if verbose and logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"🔍 Callback detection for concept '{concept_name}':")
            logger.debug(f"   original callback: '{callback_name}'")
            logger.debug(f"   db_name: '{db_name}'")
            logger.debug(f"   has sources: {hasattr(definition, 'sources')}")

        if db_name and hasattr(definition, 'sources') and db_name in definition.sources:
            db_sources = definition.sources[db_name]
            # db_sources is a list of ConceptSource objects, but concept-dict.
            if isinstance(db_sources, list):
                for db_source in db_sources:
                    if hasattr(db_source, '__dict__'):
                        # This is a ConceptSource object
                        db_source_dict = db_source.__dict__
                    else:
                        # This is already a dict
                        db_source_dict = db_source

                    if 'callback' in db_source_dict and db_source_dict['callback'] is not None:
                        # Use database-specific callback only if explicitly specified
                        callback_name = db_source_dict['callback']
                        if verbose and logger.isEnabledFor(logging.DEBUG):
                            logger.debug(f"🔄 Using {db_name}-specific callback '{callback_name}' for '{concept_name}'")
                        break
            else:
                # db_sources is a dict (loaded from JSON)
                if 'callback' in db_sources and db_sources['callback'] is not None:
                    callback_name = db_sources['callback']
                    if verbose and logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"🔄 Using {db_name}-specific callback '{callback_name}' for '{concept_name}'")

        # Validate callback_name before execution
        if callback_name is None:
            raise ValueError(f"Concept '{concept_name}' has no callback specified. Both original and database-specific callbacks are None.")

        if verbose and logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"🎯 Executing callback '{callback_name}' for concept '{concept_name}' with {len(sub_tables)} sub-tables")

        result = execute_concept_callback(callback_name, sub_tables, ctx)
        validate_creatinine_keys = (
            db_name == "mimic" and concept_name == "kdigo_creatinine_input"
        )
        rejected_rows = 0
        if validate_creatinine_keys and not result.data.empty:
            stay_key = "icustay_id"
            stays = self._stay_table(data_source, "icustays", columns=[stay_key])
            keys = result.data.reindex(columns=[stay_key, result.index_column])
            clock = keys[result.index_column]
            if pd.api.types.is_datetime64_any_dtype(clock):
                finite_clock = clock.notna() & (not align_to_admission)
            else:
                numeric_clock = pd.to_numeric(clock, errors="coerce")
                finite_clock = np.isfinite(numeric_clock).fillna(False)
            valid = keys[stay_key].isin(stays[stay_key].dropna()) & finite_clock
            rejected_rows = int((~valid).sum())
            if rejected_rows:
                result.data = result.data.loc[valid].copy()
        if callback_name in _PREAGGREGATED_CALLBACK_OUTPUTS:
            result._pre_aggregated = True

        # 🔧 回调执行后释放子概念的中间内存
        # sub_tables 在回调内已经被消费，可以释放
        del sub_tables
        release_memory()

        # CRITICAL: Align WinTbl result time columns immediately after callback
        # This ensures that when this concept is used as a sub-concept in parent recursion,
        # it already has numeric time columns (not datetime)
        from ..table import WinTbl
        if isinstance(result, WinTbl) and align_to_admission and not result.data.empty:
            idx_col = result.index_var
            dur_col = result.dur_var
            id_cols = result.id_vars
            
            # Align index_var if it's still datetime
            if idx_col and idx_col in result.data.columns and pd.api.types.is_datetime64_any_dtype(result.data[idx_col]):
                if verbose and logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "   Aligning WinTbl result '%s': index_var=%s (datetime -> hours)",
                        concept_name,
                        idx_col,
                    )
                result.data = self._align_time_to_admission(
                    result.data,
                    data_source,
                    id_cols,
                    idx_col,
                    pre_admission_hours=(
                        self._pre_admission_hours_from_kwargs(kwargs)
                    ),
                )
            
            # Convert dur_var from timedelta to hours
            if dur_col and dur_col in result.data.columns and pd.api.types.is_timedelta64_dtype(result.data[dur_col]):
                if verbose and logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "   Converting WinTbl result '%s': dur_var=%s (timedelta -> hours)",
                        concept_name,
                        dur_col,
                    )
                result.data[dur_col] = result.data[dur_col].dt.total_seconds() / 3600.0
                _declare_dur_var_hours(result.data)

        # R代码中，递归概念的回调返回结果就是最终结果，不需要再次聚合
        # aggregate参数已经在加载子概念时应用了
        # 我们只需要应用时间对齐和interval处理（如果需要）
        
        # Apply interval alignment and aggregation for recursive concepts
        # Handle both ICUTable and WinTbl
        if isinstance(result, WinTbl):
            idx_col = result.index_var
            dur_col = result.dur_var  # WinTbl 还有 duration 列
        else:
            idx_col = result.index_column
            dur_col = None
        
        if interval is not None and idx_col and idx_col in result.data.columns:
            from ..io.ts_utils import change_interval
            
            # 关键修复：如果时间列是datetime类型但应该是numeric（align_to_admission=True），
            # 强制转换为相对小时数
            # 对于 WinTbl，需要同时转换 index_var 和 dur_var
            if align_to_admission and not result.data.empty and idx_col in result.data.columns:
                if pd.api.types.is_datetime64_any_dtype(result.data[idx_col]):
                    # 时间列是datetime，但应该是numeric（相对ICU入院时间的小时数）
                    # 这可能是因为callback复制了数据但没有保持类型转换
                    # 强制重新对齐
                    if isinstance(result, WinTbl):
                        id_cols = result.id_vars
                    else:
                        id_cols = result.id_columns
                    
                    # 对齐 index_var（开始时间）
                    result.data = self._align_time_to_admission(
                        result.data,
                        data_source,
                        id_cols,
                        idx_col,
                        pre_admission_hours=(
                            self._pre_admission_hours_from_kwargs(kwargs)
                        ),
                    )
                    
                    # WinTbl 特殊处理：dur_var（持续时间）也需要转换
                    # 注意：dur_var 是时间间隔（如 timedelta），需要转换为小时数
                    if dur_col and dur_col in result.data.columns:
                        if pd.api.types.is_timedelta64_dtype(result.data[dur_col]):
                            # timedelta 转换为小时数
                            result.data[dur_col] = result.data[dur_col].dt.total_seconds() / 3600.0
                            _declare_dur_var_hours(result.data)
                        elif pd.api.types.is_datetime64_any_dtype(result.data[dur_col]):
                            # 如果是 datetime（不应该，但保险起见），记录警告
                            logger.warning(f"WinTbl dur_var '{dur_col}' is of datetime type; expected timedelta")
            
            # Align time to ICU admission if requested
            if align_to_admission and not result.data.empty:
                # Get id_columns based on result type
                if isinstance(result, WinTbl):
                    id_cols = result.id_vars
                else:
                    id_cols = result.id_columns
                
                # 只有在时间列不是numeric类型时才对齐（避免重复对齐）
                if not pd.api.types.is_numeric_dtype(result.data[idx_col]):
                    result.data = self._align_time_to_admission(
                        result.data,
                        data_source,
                        id_cols,
                        idx_col,
                        pre_admission_hours=(
                            self._pre_admission_hours_from_kwargs(kwargs)
                        ),
                    )
                    
                    # WinTbl: 同时转换 dur_var
                    if dur_col and dur_col in result.data.columns:
                        if pd.api.types.is_timedelta64_dtype(result.data[dur_col]):
                            result.data[dur_col] = result.data[dur_col].dt.total_seconds() / 3600.0
                            _declare_dur_var_hours(result.data)
            
            # CRITICAL: Expand WinTbl to time series before applying interval aggregation
            # WinTbl represents time windows (start_time, duration) and must be expanded
            # to individual time points when interval is specified
            if isinstance(result, WinTbl) and not result.data.empty:
                idx_col = result.index_var
                dur_col = result.dur_var
                id_cols = result.id_vars
                
                if idx_col and dur_col and idx_col in result.data.columns and dur_col in result.data.columns:
                    if verbose:
                        if logger.isEnabledFor(logging.DEBUG):
                            logger.debug("   Expanding WinTbl '%s' to a time series (interval=%s)", concept_name, interval)

                    # 扩展窗口到时间序列 (vectorized; replaces an iterrows loop that
                    # ran ~200x slower on a 100k-row WinTbl).
                    interval_hours = interval.total_seconds() / 3600.0
                    extra_value_cols = [
                        c
                        for c in result.data.columns
                        if c not in [idx_col, dur_col] and c not in id_cols
                    ]
                    expanded_df = _expand_wintbl_vectorized(
                        result.data,
                        idx_col=idx_col,
                        dur_col=dur_col,
                        id_cols=list(id_cols),
                        value_columns=extra_value_cols,
                        interval_hours=interval_hours,
                        end_mode="raw",
                    )

                    if not expanded_df.empty:
                        value_col = [c for c in expanded_df.columns if c not in id_cols and c != idx_col]
                        value_col = value_col[0] if value_col else None
                        result = ICUTable(
                            data=expanded_df,
                            id_columns=id_cols,
                            index_column=idx_col,
                            value_column=value_col,
                            unit_column=None,
                            time_columns=[],
                        )
                        if logger.isEnabledFor(logging.DEBUG):
                            logger.debug("   ✅ Expansion finished: %d rows", len(expanded_df))
                        elif verbose:
                            print(f"   ✅ 扩展完成: {len(expanded_df)} 行")
                    else:
                        # 没有数据，返回空的 ICUTable
                        result = ICUTable(
                            data=pd.DataFrame(columns=[*id_cols, idx_col]),
                            id_columns=id_cols,
                            index_column=idx_col,
                            value_column=None,
                            unit_column=None,
                            time_columns=[],
                        )
            
            # Apply change_interval: round to interval and aggregate same-hour records
            # CRITICAL: For sofa_single type callbacks (sofa_coag, sofa_liver, sofa_cns),
            # the sub-concept already has the correct time points after interval alignment.
            # The callback just calculates a new column and removes the input column,
            # so time points should remain unchanged. However, ricu_code still applies
            # change_interval after callback, so we do the same for consistency.
            # But we should NOT re-aggregate if the result already has the correct interval.
            
            # 确定聚合方法：使用传入的aggregator或definition.aggregate
            agg_method = agg_value if agg_value not in (None, False, "auto") else None
            if agg_method in (None, "auto"):
                agg_method = None
            # 🔧 REFACTOR 2026-06: 概念级窗口聚合覆盖统一查 WINDOW_AGGREGATE_OVERRIDES
            # （单一声明式来源，见模块顶部）。语义逐字保留：
            #   - gcs (force=True): 取窗口最小值，即使传入别的聚合也覆盖（recursive GCS 取最差）。
            #     GCS 子分量不在表中，仍走默认 median。
            #   - sofa_cardio / sofa2_cardio (force=False): 仅在未确定聚合时取 max，
            #     保留升压药驱动的最高严重度（默认 median 会稀释尖峰，ricu 取窗口最大）。
            # 注：VASO_RATE_CONCEPTS 不在表中——R ricu 对其也用默认 median，2024-12 已纠正
            # 历史上误用的 max 聚合（曾导致 norepi_rate 等与 ricu 不一致）。
            agg_method = resolve_window_aggregate(concept_name, agg_method)
            # 如果仍然没有指定，根据值列类型自动选择
            if agg_method is None:
                # Get value column based on result type
                if isinstance(result, WinTbl):
                    value_col = None  # WinTbl doesn't have a single value column
                else:
                    value_col = getattr(result, 'value_column', None)
                
                if value_col and value_col in result.data.columns:
                    # Declared value kind, not the dtype this batch produced.
                    from .value_kind import declared_value_kind, default_aggregate

                    agg_method = default_aggregate(
                        declared_value_kind(definition, database=getattr(data_source.config, "name", "")),
                        nullable_status=any(
                            _is_nullable_status_source(concept_name, src)
                            for src in definition.for_data_source(data_source.config)
                        ),
                    )
                else:
                    # Default to 'first' if no value column found
                    agg_method = 'first'
            
            # 只有指定了聚合方法时才应用change_interval
            # For sofa_single type, the time points should already be correct,
            # but we still apply change_interval to match ricu_code's behavior
            # Skip if result is still WinTbl (not expanded)
            # 🔧 FIX 2026-02: 对于 target='id_tbl' 的概念（如 height, weight），
            # 跳过 change_interval。R ricu 中 load_id 不按时间聚合，
            # 只在 aggregate.id_tbl 中按患者 ID 取中位数。
            # 如果先按时间聚合再按患者聚合，会得到 median-of-medians 而非 median-of-all。
            is_id_tbl_target = definition and getattr(definition, 'target', 'ts_tbl') == 'id_tbl'
            has_time_column = getattr(result, 'index_column', None)
            if agg_method and has_time_column and has_time_column in result.data.columns and not result.data.empty and not isinstance(result, WinTbl) and not is_id_tbl_target:
                evidence_columns = [col for col in result.data.columns
                                    if col.startswith(f"{concept_name}_")]
                protect_urine = concept_name in {"uo_6h", "uo_12h", "uo_24h", "urine24", "urine24_est"} and bool(evidence_columns)
                try:
                    fill_missing = self._should_fill_gaps(concept_name, definition)
                    fill_method = self._get_fill_method(concept_name, definition)
                    combined_result = change_interval(
                        result,
                        interval=interval,
                        aggregation=agg_method,
                        fill_gaps=fill_missing,
                        fill_method=fill_method,
                        copy=False,
                        time_unit="hours",
                        row_evidence_columns=evidence_columns if protect_urine else None,
                    )
                    
                    # Extract data if ICUTable is returned
                    if hasattr(combined_result, 'data'):
                        result.data = combined_result.data
                    else:
                        result.data = combined_result
                except TYPED_VALUE_FAILURES:
                    raise
                except Exception as e:
                    if protect_urine:
                        raise ConceptError(f"Cannot resample {concept_name} evidence: {e}") from e
                    # If change_interval fails, log but continue
                    if verbose:
                        print(f"  ⚠️ 警告: {concept_name} 的interval处理失败: {e}")

        # 🔧 NOTE: 不过滤负时间（入ICU前的数据），ricu 保留这些数据

        if validate_creatinine_keys:
            n_rows, present = _availability_table_stats(result, concept_name)
            set_table_availability(
                result,
                ConceptAvailabilityRecord(
                    concept=concept_name,
                    database=db_name,
                    reason="mapped_present" if present else "data_missing",
                    n_rows=n_rows,
                    n_rejected_rows=rejected_rows,
                ),
            )
        return result

    def _merge_partial_wide_result(
        self,
        merged_df: pd.DataFrame,
        tables: Mapping[str, ICUTable],
        concept_names: List[str],
        covered_names: set[str],
        data_source: Optional['ICUDataSource'] = None,
    ) -> Optional[pd.DataFrame]:
        """Merge a pre-built wide batch result with a small number of remaining simple tables."""
        if merged_df is None or merged_df.empty:
            return None

        # Add columns without mutating the producer-owned wide frame.  A
        # shallow copy keeps the dense value blocks shared until a new column
        # is assigned.
        result = merged_df.copy(deep=False)
        id_col = result.columns[0]
        if 'charttime' not in result.columns:
            return None

        remaining = [name for name in concept_names if name not in covered_names]

        merge_keys = [id_col, 'charttime']

        # 🚀 Collect remaining concept frames first, then merge with batch result once
        # This avoids N sequential merges on the large batch DataFrame (12M+ rows).
        # Instead: merge small remaining frames together, then single merge with batch.
        remaining_frames = []
        for name in remaining:
            table = tables.get(name)
            if table is None:
                continue
            if isinstance(table, WinTbl):
                return None
            if not hasattr(table, 'data') or getattr(table, 'index_column', None) != 'charttime':
                return None
            frame = table.data
            if frame is None or frame.empty:
                continue
            if id_col not in frame.columns or 'charttime' not in frame.columns:
                return None
            if name not in frame.columns:
                return None
            # This path aligns one value column.  A concept that carries
            # published companions (source item, specimen status, evidence
            # receipts) takes the full merge, which keeps them beside the
            # value; projecting here dropped them whenever four or more
            # concepts shared a long table (2026-11-04 audit round 6).
            from ..concept_output_sources import SOURCE_ITEM_OUTPUT_COLUMNS, SPECIMEN_STATUS_OUTPUT_COLUMNS
            from ..scores.urine_output import urine_availability_columns

            companions = (
                *SOURCE_ITEM_OUTPUT_COLUMNS.get(name, ()),
                *SPECIMEN_STATUS_OUTPUT_COLUMNS.get(name, ()),
                *urine_availability_columns(name),
                f"{name}_observed",
                f"{name}_available",
                f"{name}_time",
            )
            if any(column in frame.columns for column in companions):
                return None
            frame = frame[merge_keys + [name]]
            remaining_frames.append(frame)

        if remaining_frames:
            # Exact key matching is mandatory here. ``charttime`` is an
            # ICU-relative floating-point hour and valid sources can have
            # different within-hour phases (for example -0.3833 and 0.0).
            # The former fast path cast times to int64 before hashing, which
            # truncated those values into the same integer hour and silently
            # attached measurements to another concept's timestamp.  It also
            # made the key index non-unique whenever two fractional times fell
            # in one hour.  A MultiIndex preserves the exact (id, charttime)
            # pair while retaining vectorized lookup.
            batch_idx_map = pd.MultiIndex.from_frame(
                result.loc[:, merge_keys],
                names=merge_keys,
            )
            if not batch_idx_map.is_unique:
                return None

            prepared_frames = []
            for frame in remaining_frames:
                name = [c for c in frame.columns if c not in merge_keys][0]
                if name in result.columns:
                    return None
                source = frame[name]
                # This low-allocation path supports the numeric/boolean
                # concepts it was designed for.  Text/category semantics need
                # the normal merge fallback rather than a lossy numeric cast.
                if not (
                    pd.api.types.is_numeric_dtype(source.dtype)
                    or pd.api.types.is_bool_dtype(source.dtype)
                ):
                    return None
                frame_idx = pd.MultiIndex.from_frame(
                    frame.loc[:, merge_keys],
                    names=merge_keys,
                )
                if not frame_idx.is_unique:
                    return None
                indexer = batch_idx_map.get_indexer(frame_idx)
                matched = indexer >= 0
                prepared_frames.append((name, frame, indexer, matched))

            extra_frames = []
            for name, frame, indexer, matched in prepared_frames:
                source = frame[name]
                if pd.api.types.is_bool_dtype(source.dtype):
                    aligned = pd.Series(
                        pd.NA,
                        index=pd.RangeIndex(len(result)),
                        dtype="boolean",
                    )
                elif pd.api.types.is_integer_dtype(source.dtype):
                    bits = max(8, int(getattr(source.dtype, "itemsize", 8)) * 8)
                    prefix = (
                        "UInt"
                        if pd.api.types.is_unsigned_integer_dtype(source.dtype)
                        else "Int"
                    )
                    aligned = pd.Series(
                        pd.NA,
                        index=pd.RangeIndex(len(result)),
                        dtype=f"{prefix}{bits}",
                    )
                else:
                    try:
                        aligned = pd.Series(
                            np.nan,
                            index=pd.RangeIndex(len(result)),
                            dtype=source.dtype,
                        )
                    except (TypeError, ValueError):
                        aligned = pd.Series(
                            np.nan,
                            index=pd.RangeIndex(len(result)),
                            dtype="float64",
                        )
                matched_source_positions = np.flatnonzero(matched)
                aligned.iloc[indexer[matched]] = source.iloc[
                    matched_source_positions
                ].to_numpy(copy=False)
                result[name] = aligned.array

                if not matched.all():
                    extra_frames.append(
                        frame.iloc[np.flatnonzero(~matched)].reset_index(drop=True)
                    )

            # Unmatched keys are normally a small minority.  Merge only those
            # exact-key fragments, then append them once to the large frame.
            if extra_frames:
                extras = extra_frames[0]
                for extra in extra_frames[1:]:
                    extras = extras.merge(
                        extra,
                        on=merge_keys,
                        how="outer",
                        sort=False,
                        validate="one_to_one",
                    )
                result = pd.concat([result, extras], ignore_index=True, sort=False)

        final_cols = [id_col, 'charttime']
        final_cols.extend([name for name in concept_names if name in result.columns])
        final_cols.extend([c for c in result.columns if c not in final_cols])
        return result[final_cols].reset_index(drop=True)

    @staticmethod
    def _build_sub_aggregate(
        aggregate_spec: object,
        sub_names: List[str],
    ) -> Optional[Mapping[str, object]]:
        def normalise(value: object) -> object:
            if isinstance(value, (list, tuple)):
                if len(value) == 1:
                    return normalise(value[0])
                return [normalise(item) for item in value]
            return value

        if aggregate_spec is None:
            return None

        if isinstance(aggregate_spec, Mapping):
            return {name: normalise(aggregate_spec.get(name)) for name in sub_names}

        if isinstance(aggregate_spec, (list, tuple)):
            return {
                name: normalise(aggregate_spec[i])
                for i, name in enumerate(sub_names)
                if i < len(aggregate_spec)
            }

        return {name: normalise(aggregate_spec) for name in sub_names}

    @staticmethod
    def _coerce_final_aggregator(aggregator: object) -> object:
        if isinstance(aggregator, (list, tuple, dict)):
            return "auto"
        return aggregator

    def _load_fun_item(
        self,
        concept_name: str,
        definition: ConceptDefinition,
        source: ConceptSource,
        data_source: ICUDataSource,
        *,
        aggregator: object,
        patient_ids: Optional[Iterable[object]],
        **kwargs,  # Additional parameters (not used in fun_item but accepted for consistency)
    ) -> ICUTable:
        callback = (source.callback or "").strip()

        if callback == "fio2_set_hourly":
            return load_fio2_set(definition, source, data_source, patient_ids)
        if callback == "c565_renal_history_fields":
            return load_renal_history_field(concept_name, data_source, patient_ids)

        if callback == "los_callback":
            # 🚀 性能优化：传递 target 类型，对于 id_tbl 不生成时间网格
            target_type = definition.target if hasattr(definition, 'target') else None
            raw = self._load_fun_item_los(concept_name, source, data_source, patient_ids, target_type=target_type)
        elif callback == "sic_case_landmark_fields":
            from .sic_landmark import SIC_CASE_LANDMARK_COLUMNS, SIC_CASE_SOURCE_COLUMNS, sic_case_landmark_fields

            if (data_source.config.name or "").lower() != "sic" or concept_name not in SIC_CASE_LANDMARK_COLUMNS:
                raise ValueError("SIC case landmark callback requires a registered SIC field")
            if isinstance(patient_ids, Mapping):
                # The public API supplies database-specific identifiers as a
                # mapping. Iterating that mapping would select its key (the
                # literal string "CaseID") instead of the patient IDs.
                case_keys = [key for key in patient_ids if str(key).lower() == "caseid"]
                if len(case_keys) != 1:
                    raise ValueError("SIC case landmark requires one CaseID identifier list")
                values = patient_ids[case_keys[0]]
                if values is None or isinstance(values, (str, bytes, Mapping)):
                    raise ValueError("SIC case landmark requires one CaseID identifier list")
                selected_ids = list(values)
            else:
                selected_ids = list(patient_ids) if patient_ids is not None else None
            filters = [FilterSpec(column="CaseID", op=FilterOp.IN, value=selected_ids)] if selected_ids is not None else None
            cases = data_source.load_table("cases", columns=list(SIC_CASE_SOURCE_COLUMNS), filters=filters).data
            if selected_ids is not None:
                cases = cases.loc[cases["CaseID"].isin(selected_ids)]
            from ..source_death_times import sic_discharge_codes

            references = data_source.load_table(
                "d_references", columns=["ReferenceGlobalID", "ReferenceValue", "ReferenceName"],
            ).data
            derived = sic_case_landmark_fields(cases, sic_discharge_codes(references))
            raw = ICUTable(
                data=derived[["CaseID", concept_name]], id_columns=["CaseID"],
                index_column=None, value_column=concept_name,
            )
        elif callback == "weight_admit_strict_fields":
            # S740: leakage-free stay weight fields (owner: concept/weight_strict.py).
            from .weight_strict import FIELDS, strict_weight_fields

            if concept_name not in FIELDS:
                raise ValueError("weight_admit_strict_fields serves only its registered fields")
            derived, id_column = strict_weight_fields(data_source, patient_ids)
            raw = ICUTable(
                data=derived[[id_column, concept_name]], id_columns=[id_column],
                index_column=None, value_column=concept_name,
            )
        elif callback == "service_at_admission":
            from .service_at_admission import service_at_admission

            stay_config = data_source.config.id_configs.get("icustay")
            stay_column = stay_config.id if stay_config is not None else "stay_id"
            if isinstance(patient_ids, Mapping):
                values = patient_ids.get(stay_column)
                selected_ids = list(values) if values is not None else None
            else:
                selected_ids = list(patient_ids) if patient_ids is not None else None
            stay_filters = [FilterSpec(column=stay_column, op=FilterOp.IN, value=selected_ids)] if selected_ids is not None else None
            stays = data_source.load_table("icustays", columns=[stay_column, "hadm_id", "intime"], filters=stay_filters, verbose=False).data
            if selected_ids is not None:
                stays = stays.loc[stays[stay_column].isin(selected_ids)]
            hadm_ids = stays["hadm_id"].dropna().unique().tolist()
            services = data_source.load_table(
                "services", columns=["hadm_id", "transfertime", "curr_service"],
                filters=[FilterSpec(column="hadm_id", op=FilterOp.IN, value=hadm_ids)], verbose=False,
            ).data
            derived = service_at_admission(
                stays, services, service_map=source.params.get("service_map") or {},
                stay_column=stay_column, value_column=concept_name,
            )
            raw = ICUTable(data=derived, id_columns=[stay_column], index_column=None, value_column=concept_name)
        elif "fwd_concept" in callback:
            raw = self._load_fun_item_forward(
                concept_name,
                source,
                data_source,
                patient_ids,
            )
        else:
            raise NotImplementedError(
                f"Function item callback '{callback}' is not yet supported."
            )

        agg_value = aggregator
        if callback == "service_at_admission":
            # One service per stay by construction.
            aggregator = False
        if callback == "weight_admit_strict_fields":
            # One reading per stay by construction; a median would undo the rule.
            agg_value = False
        if callback == "sic_case_landmark_fields":
            if aggregator not in (None, False, "auto"):
                raise ValueError("SIC case landmark fields cannot be re-aggregated")
            # The callback already proves one row per CaseID. Pandas any()
            # would turn a single unknown Boolean into False here.
            agg_value = False
        if agg_value in (None, "auto") and definition.aggregate is not None:
            agg_value = definition.aggregate

        agg_value = self._coerce_final_aggregator(agg_value)

        # WinTbl 不需要聚合，直接返回
        from ..table import WinTbl
        if isinstance(raw, WinTbl):
            return raw

        if agg_value is not False:
            frame = self._apply_aggregation(
                raw.data,
                raw.value_column or concept_name,
                list(raw.id_columns),
                raw.index_column,
                raw.unit_column,
                agg_value,
            )
            raw = ICUTable(
                data=frame,
                id_columns=list(raw.id_columns),
                index_column=raw.index_column,
                value_column=raw.value_column or concept_name,
                unit_column=raw.unit_column,
                time_columns=list(raw.time_columns),
            )

        return raw

    def _load_fun_item_los(
        self,
        concept_name: str,
        source: ConceptSource,
        data_source: ICUDataSource,
        patient_ids: Optional[Iterable[object]],
        target_type: Optional[str] = None,
    ) -> ICUTable:
        """Load LOS (Length of Stay) concept.
        
        RICU behavior: los_hosp uses win_type='hadm' to calculate hospital LOS,
        but returns results keyed by stay_id (ICU level), not hadm_id.
        This requires joining admissions table with icustays table.
        
        Args:
            concept_name: Name of the concept (e.g., 'los_hosp', 'los_icu')
            source: Concept source configuration
            data_source: Data source instance
            patient_ids: Optional patient ID filter
            target_type: Concept target type ('id_tbl' for static values, None for time series)
        
        Returns:
            ICUTable with LOS data keyed by the primary ID (stay_id for MIIV)
        """
        win_type = source.params.get("win_type")
        if not win_type:
            raise ValueError("los_callback requires 'win_type' parameter.")

        id_cfg = data_source.config.id_configs.get(win_type)
        # 🔧 FIX: 允许 end 为空（HiRID 需要从 observations 合成 end 时间）
        if id_cfg is None or not id_cfg.table or not id_cfg.start:
            raise ValueError(f"Identifier configuration for '{win_type}' is incomplete.")
        
        # 🔧 2026-02-04 FIX: 确定目标 ID 类型（RICU 默认使用 icustay 级别）
        # 获取数据库的主 ID 配置（通常是 icustay）
        primary_id_type = None
        primary_id_cfg = None
        for id_type, cfg in data_source.config.id_configs.items():
            if id_type == 'icustay' or (cfg.position and cfg.position == 3):
                primary_id_type = id_type
                primary_id_cfg = cfg
                break
        
        # 如果没有 icustay，使用 win_type 本身
        if primary_id_cfg is None:
            primary_id_type = win_type
            primary_id_cfg = id_cfg
        
        # 决定是否需要 ID 映射
        need_id_mapping = (win_type != primary_id_type and primary_id_cfg is not None)

        # 🔧 FIX: 如果 id_cfg 没有 end，使用占位符名称（将在后续合成）
        end_col_name = id_cfg.end if id_cfg.end else '_synthesized_end'
        
        required_cols = [id_cfg.id, id_cfg.start]
        if id_cfg.end:
            required_cols.append(id_cfg.end)
        
        table = data_source.load_table(id_cfg.table, columns=required_cols)

        base_frame = table.data.copy()
        
        # 🔧 HiRID 特殊处理：如果没有 end 列，从 observations 合成
        if not id_cfg.end or end_col_name not in base_frame.columns:
            fallback = self._synthesise_los_column(end_col_name, data_source, base_frame)
            if fallback is not None:
                base_frame[end_col_name] = fallback
            else:
                raise KeyError(
                    f"Required end column missing for LOS calculation and cannot be synthesized for '{data_source.config.name}'"
                )
        
        missing_required = [col for col in [id_cfg.id, id_cfg.start, end_col_name] if col not in base_frame.columns]
        if missing_required:
            for column in missing_required:
                fallback = self._synthesise_los_column(column, data_source, base_frame)
                if fallback is None:
                    raise KeyError(
                        f"Required column '{column}' missing for LOS calculation in table '{id_cfg.table}'"
                    )
                base_frame[column] = fallback

        frame = base_frame[[id_cfg.id, id_cfg.start, end_col_name]].copy()
        frame = frame.dropna(subset=[id_cfg.start, end_col_name])

        # Detect time format and database type
        start_col = frame[id_cfg.start]
        end_col = frame[end_col_name]  # 🔧 FIX: 使用 end_col_name 而不是 id_cfg.end
        is_numeric_time = pd.api.types.is_numeric_dtype(start_col)
        ds_name = (data_source.config.name or "").lower()
        
        # Determine time unit: eICU uses minutes, AUMC is converted to minutes by datasource, SICdb uses seconds
        is_eicu = ds_name.startswith("eicu")
        is_sic = ds_name == "sic"
        is_aumc = ds_name == "aumc"
        
        if is_numeric_time:
            start_val = pd.to_numeric(start_col, errors="coerce")
            end_val = pd.to_numeric(end_col, errors="coerce")
            valid_mask = start_val.notna() & end_val.notna() & (end_val >= start_val)
            frame = frame.loc[valid_mask].copy()
            if frame.empty:
                return ICUTable(
                    data=pd.DataFrame(columns=[id_cfg.id, concept_name]),
                    id_columns=[id_cfg.id],
                    index_column=None,
                    value_column=concept_name,
                )
            
            if is_eicu or is_aumc:
                # eICU: times are relative MINUTES from ICU admission
                # AUMC: datasource.py converts ms→minutes when loading, so also minutes here
                los_days = (end_val.loc[valid_mask] - start_val.loc[valid_mask]) / (60 * 24)
                duration_hours = (end_val.loc[valid_mask] - start_val.loc[valid_mask]) / 60
                start_hours = start_val.loc[valid_mask] / 60
            elif is_sic:
                # SICdb: times are relative SECONDS from admission
                los_days = (end_val.loc[valid_mask] - start_val.loc[valid_mask]) / (3600 * 24)
                duration_hours = (end_val.loc[valid_mask] - start_val.loc[valid_mask]) / 3600
                start_hours = start_val.loc[valid_mask] / 3600
            else:
                # HiRID: times are relative MILLISECONDS from admission
                los_days = (end_val.loc[valid_mask] - start_val.loc[valid_mask]) / (1000 * 60 * 60 * 24)
                duration_hours = (end_val.loc[valid_mask] - start_val.loc[valid_mask]) / (1000 * 60 * 60)
                start_hours = start_val.loc[valid_mask] / (1000 * 60 * 60)
            
            frame[concept_name] = los_days
        else:
            # MIIV/eICU/HiRID: times are datetime objects
            start_time = pd.to_datetime(start_col, errors="coerce")
            end_time = pd.to_datetime(end_col, errors="coerce")
            
            # 🔧 FIX: 统一时区（如果一个有时区一个没有）
            # HiRID 的合成 end_time 可能是 tz-aware (UTC)，而 start_time 可能是 tz-naive
            if start_time.dt.tz is None and end_time.dt.tz is not None:
                # 移除 end_time 的时区信息
                end_time = end_time.dt.tz_localize(None)
            elif start_time.dt.tz is not None and end_time.dt.tz is None:
                # 移除 start_time 的时区信息
                start_time = start_time.dt.tz_localize(None)
            
            valid_mask = start_time.notna() & end_time.notna() & (end_time >= start_time)
            frame = frame.loc[valid_mask].copy()
            if frame.empty:
                return ICUTable(
                    data=pd.DataFrame(columns=[id_cfg.id, concept_name]),
                    id_columns=[id_cfg.id],
                    index_column=None,
                    value_column=concept_name,
                )
            frame[concept_name] = (end_time.loc[valid_mask] - start_time.loc[valid_mask]).dt.total_seconds() / 86400.0
            duration_hours = (end_time.loc[valid_mask] - start_time.loc[valid_mask]).dt.total_seconds() / 3600.0
            start_hours = None  # Will use datetime-based approach

        frame = frame[frame[concept_name] >= 0]
        if frame.empty:
            return ICUTable(
                data=pd.DataFrame(columns=[id_cfg.id, concept_name]),
                id_columns=[id_cfg.id],
                index_column=None,
                value_column=concept_name,
            )

        if patient_ids is not None:
            if isinstance(patient_ids, dict):
                candidates = patient_ids.get(id_cfg.id) or patient_ids.get(str(id_cfg.id)) or []
            else:
                candidates = patient_ids
            if candidates:
                mask = frame[id_cfg.id].isin(set(candidates))
                frame = frame[mask]
                if is_numeric_time:
                    duration_hours = duration_hours.loc[frame.index]
                    start_hours = start_hours.loc[frame.index]
                else:
                    duration_hours = duration_hours.loc[frame.index]

        if frame.empty:
            return ICUTable(
                data=pd.DataFrame(columns=[id_cfg.id, concept_name]),
                id_columns=[id_cfg.id],
                index_column=None,
                value_column=concept_name,
            )

        # 🚀 性能优化：对于 id_tbl 目标的概念（如 los_hosp），不生成时间网格
        # 直接返回每个患者一行数据，而不是按小时展开
        if target_type == 'id_tbl':
            # 🔧 2026-02-04 FIX: 如果需要 ID 映射，将 hadm_id 映射到 stay_id
            if need_id_mapping and primary_id_cfg is not None:
                # 加载 ICU stays 表来获取 hadm_id -> stay_id 映射
                icu_table = data_source.load_table(primary_id_cfg.table)
                icu_df = icu_table.data.copy()
                
                # 确保两个表有共同的连接键（通常是 hadm_id 或 subject_id）
                # 对于 MIIV: admissions.hadm_id -> icustays.hadm_id -> icustays.stay_id
                join_col = id_cfg.id  # hadm_id
                
                if join_col in icu_df.columns and primary_id_cfg.id in icu_df.columns:
                    # 合并：frame[hadm_id, los_hosp] + icu_df[hadm_id, stay_id]
                    result_df = frame[[id_cfg.id, concept_name]].merge(
                        icu_df[[join_col, primary_id_cfg.id]].drop_duplicates(),
                        on=join_col,
                        how='inner'
                    )
                    # 每个 stay_id 只保留一行（如果一个 hadm 有多个 ICU stays，取第一个）
                    result_df = result_df.drop_duplicates(subset=[primary_id_cfg.id])
                    result_df = result_df[[primary_id_cfg.id, concept_name]]
                    
                    # 应用患者过滤
                    if patient_ids is not None:
                        if isinstance(patient_ids, dict):
                            candidates = patient_ids.get(primary_id_cfg.id) or list(patient_ids.values())[0] if patient_ids else []
                        else:
                            candidates = list(patient_ids)
                        if candidates:
                            result_df = result_df[result_df[primary_id_cfg.id].isin(set(candidates))]
                    
                    return ICUTable(
                        data=result_df,
                        id_columns=[primary_id_cfg.id],
                        index_column=None,
                        value_column=concept_name,
                    )
            
            # 静态值：每个患者只有一行（无需映射的情况）
            result_df = frame[[id_cfg.id, concept_name]].copy()
            return ICUTable(
                data=result_df,
                id_columns=[id_cfg.id],
                index_column=None,
                value_column=concept_name,
            )

        # Generate hourly time grid (only for time-series concepts)
        rows: List[dict] = []
        for idx, row in frame.iterrows():
            stay_id = row[id_cfg.id]
            los_val = row[concept_name]
            dur_h = duration_hours.loc[idx] if hasattr(duration_hours, 'loc') else duration_hours[idx]
            
            if pd.isna(dur_h) or dur_h < 0:
                continue
            
            if is_numeric_time:
                # AUMC: use relative hours directly
                st_h = start_hours.loc[idx] if hasattr(start_hours, 'loc') else start_hours[idx]
                # Generate hourly grid from (start - 1) to end
                start_hour = int(st_h) - 1
                end_hour = int(st_h + dur_h) + 1
                for hour in range(start_hour, end_hour):
                    rows.append({
                        id_cfg.id: stay_id,
                        "index_var": float(hour),
                        concept_name: los_val,
                    })
            else:
                # MIIV/eICU/HiRID: use datetime and convert to relative hours
                start_dt = start_time.loc[idx]
                end_dt = end_time.loc[idx]
                
                # 🔧 FIX: 对于 HiRID 和其他使用 datetime 的数据库，
                # 直接计算相对小时数，而不是存储 datetime
                # 从 start_dt - 1小时 开始，到 end_dt 结束
                start_hour = -1  # 从 admission 前 1 小时开始
                end_hour = int((end_dt - start_dt).total_seconds() / 3600) + 1
                for hour in range(start_hour, end_hour):
                    rows.append({
                        id_cfg.id: stay_id,
                        "index_var": float(hour),
                        concept_name: los_val,
                    })

        if not rows:
            return ICUTable(
                data=pd.DataFrame(columns=[id_cfg.id, concept_name]),
                id_columns=[id_cfg.id],
                index_column=None,
                value_column=concept_name,
            )

        ts_df = pd.DataFrame(rows)
        # Note: For los_icu, index_var is already in hours relative to ICU admission,
        # so we skip _align_time_to_admission which would incorrectly divide by 60 again for eICU
        ts_df["index_var"] = pd.to_numeric(ts_df["index_var"], errors="coerce")
        ts_df = ts_df.dropna(subset=["index_var"]).reset_index(drop=True)
        return ICUTable(
            data=ts_df,
            id_columns=[id_cfg.id],
            index_column="index_var",
            value_column=concept_name,
        )

    def _synthesise_los_column(
        self,
        column_name: str,
        data_source: ICUDataSource,
        frame: pd.DataFrame,
    ) -> Optional[pd.Series]:
        ds_name = (data_source.config.name or "").lower()
        if column_name == "unitadmitoffset" and ds_name.startswith("eicu"):
            # eICU 数据库没有 unitadmitoffset 列，这是预期行为
            # 所有时间都相对于 ICU 入院时刻（offset=0），这是正确的
            logger.debug(
                "Column '%s' not in eICU patient table; using zero offset (expected behavior).",
                column_name,
            )
            return pd.Series(0, index=frame.index, dtype="float64")
        
        # 🔧 HiRID: 合成 end 时间（从 observations 表获取每个患者的最后观察时间）
        # R ricu 在 id_win_helper.hirid_env 中使用 max(datetime) from observations
        if ds_name == "hirid" and "patientid" in frame.columns:
            try:
                from pathlib import Path
                import duckdb
                
                # 获取目标患者
                target_patients = frame['patientid'].unique().tolist()
                
                # 🚀 优化(2026-02-09): 使用 DuckDB 直接聚合，替代 PyArrow 逐文件扫描
                # 原方案：PyArrow 读250个parquet分片 → 12GB内存, 39s
                # 新方案：DuckDB SELECT MAX(datetime) GROUP BY patientid → ~100MB内存, <2s
                if hasattr(data_source, 'base_path') and data_source.base_path is not None:
                    base_path = Path(data_source.base_path)
                    obs_path = base_path / 'observations'

                    read_expr = None
                    index_path = base_path / 'observation_tables' / 'observation_tables_index.csv'
                    if index_path.is_file() and obs_path.is_dir():
                        from ..storage_layout import FORMAT_CSV, record_consumed

                        record_consumed(
                            data_source, 'observation_tables_index', (index_path,), FORMAT_CSV
                        )
                        try:
                            obs_index = pd.read_csv(index_path, usecols=['patientid', 'part'])
                            target_set = set(target_patients)
                            target_parts = (
                                obs_index.loc[obs_index['patientid'].isin(target_set), 'part']
                                .dropna()
                                .astype(int)
                                .unique()
                                .tolist()
                            )
                            target_files = []
                            seen_files = set()
                            for part in target_parts:
                                candidates = [
                                    obs_path / f"{part + 1}.parquet",
                                    obs_path / f"{part}.parquet",
                                ]
                                for candidate in candidates:
                                    if candidate.is_file() and candidate not in seen_files:
                                        target_files.append(candidate)
                                        seen_files.add(candidate)
                                        break
                            if target_files:
                                # The part subset must belong to the validated flat
                                # installation it is taken from.
                                from ..storage_layout import TableScanError, flat_table_scan

                                validated = set(flat_table_scan(data_source, "observations", obs_path))
                                stray = [file for file in target_files if file not in validated]
                                if stray:
                                    raise TableScanError(
                                        "table_scan_loader_mismatch", "observations",
                                        f"{len(stray)} indexed parts are not in the validated scan",
                                    )
                                file_list = ", ".join(f"'{_duckdb_path(file)}'" for file in target_files)
                                # 🚀 perf B1 (hirid LOS): targeted file list out of the
                                # same observation_tables converter run → shared schema.
                                # Drop union_by_name=true so DuckDB does not sweep file
                                # metadata for reconciliation.
                                read_expr = f"read_parquet([{file_list}])"
                        except StorageIntegrityError:
                            raise
                        except Exception as index_error:
                            logger.debug("HiRID observation part index lookup failed: %s", index_error)

                    if read_expr is None:
                        if data_source.resolve_bucket_directory("observations") is not None:
                            from ..storage_layout import parquet_relation
                            # MAX(datetime) per patient below: order-insensitive.
                            read_expr = parquet_relation(
                                data_source.resolve_target_files("observations", "patientid", target_patients),
                                ordered=False,
                            )
                        elif obs_path.is_dir():
                            obs_files = data_source.resolve_target_files("observations", loader=obs_path)
                            # 🚀 perf B1 (hirid LOS): same-dir parquets share schema.
                            if obs_files:
                                obs_list = ", ".join(f"'{_duckdb_path(file)}'" for file in obs_files)
                                read_expr = f"read_parquet([{obs_list}])"

                    if read_expr:
                        con = duckdb_spill.connect()
                        con.execute("SET memory_limit = '2GB'")
                        try:
                            numeric_target_patients = [
                                int(pid)
                                for pid in target_patients
                                if pd.notna(pid)
                            ]
                            if numeric_target_patients and len(numeric_target_patients) <= 1000:
                                patient_filter_sql = ", ".join(str(pid) for pid in sorted(set(numeric_target_patients)))
                                result = con.execute(f"""
                                    SELECT o.patientid, MAX(o.datetime) as end_time
                                    FROM {read_expr} o
                                    WHERE o.patientid IN ({patient_filter_sql})
                                    GROUP BY o.patientid
                                """).fetchdf()
                            else:
                                # 将患者ID列表注册为 DuckDB 表以支持大队列过滤
                                pid_df = pd.DataFrame({'patientid': target_patients})
                                con.register('target_pids', pid_df)
                                result = con.execute(f"""
                                    SELECT o.patientid, MAX(o.datetime) as end_time
                                    FROM {read_expr} o
                                    INNER JOIN target_pids t ON o.patientid = t.patientid
                                    GROUP BY o.patientid
                                """).fetchdf()
                            
                            if len(result) > 0:
                                # 与 frame 合并（保持原始索引）
                                merged = frame[['patientid']].reset_index().merge(
                                    result, on='patientid', how='left'
                                ).set_index('index')
                                
                                if 'end_time' in merged.columns:
                                    return merged['end_time']
                        finally:
                            con.close()
                            
            except StorageIntegrityError:
                raise
            except Exception as e:
                logger.warning(f"Failed to synthesize HiRID end time: {e}")
        
        # 🔧 AUMC/通用: 转换后的 parquet 可能缺少时间戳列（admittedat/dischargedat），
        # 但原始 parquet 仍保留这些列。从原始文件直接读取缺失列。
        if hasattr(data_source, 'base_path') and data_source.base_path is not None:
            try:
                from pathlib import Path
                import pyarrow.parquet as pq
                
                id_cfg = data_source.config.id_configs.get('icustay') or data_source.config.id_configs.get('patient')
                if id_cfg and id_cfg.table:
                    raw_path = Path(data_source.base_path) / f"{id_cfg.table}.parquet"
                    if raw_path.is_file():
                        # Bound to (and validated as) the table's file set.
                        (raw_path,) = data_source.resolve_target_files(id_cfg.table, loader=raw_path)
                        from ..storage_layout import unreadable_file, unreadable_file_errors

                        try:
                            schema = pq.read_schema(str(raw_path))
                            raw_tbl = (
                                pq.read_table(str(raw_path), columns=[id_cfg.id, column_name])
                                if column_name in schema.names else None
                            )
                        except unreadable_file_errors() as exc:
                            # A corrupt stay table is refused, not a column left unsynthesized.
                            raise unreadable_file(id_cfg.table, raw_path, exc) from exc
                        if raw_tbl is not None:
                            id_col = id_cfg.id
                            raw_df = raw_tbl.to_pandas()
                            merged = frame[[id_col]].reset_index().merge(
                                raw_df, on=id_col, how='left'
                            ).set_index('index')
                            if column_name in merged.columns:
                                logger.info(f"Synthesized '{column_name}' from raw parquet for '{ds_name}'")
                                return merged[column_name]
            except StorageIntegrityError:
                raise
            except Exception as e:
                logger.warning(f"Failed to synthesize column '{column_name}' from raw parquet: {e}")
        
        return None

    def _load_fun_item_forward(
        self,
        concept_name: str,
        source: ConceptSource,
        data_source: ICUDataSource,
        patient_ids: Optional[Iterable[object]],
    ) -> ICUTable:
        callback = source.callback or ""
        match = re.search(r"fwd_concept\('(.+?)'\)", callback)
        if not match:
            raise ValueError("fwd_concept callback is missing concept name.")

        base_name = match.group(1)
        # 🔧 FIX 2025-02-13: Disable fill_gaps for fwd_concept base concepts
        base_tables = self.load_concepts(
            [base_name],
            data_source,
            merge=False,
            aggregate=None,
            patient_ids=patient_ids,
            r_compatible=False,  # 确保返回原始 ICUTable 格式
        )
        if isinstance(base_tables, ICUTable):
            base_table = base_tables
        elif isinstance(base_tables, dict):
            base_table = base_tables[base_name]
        else:
            # 如果返回的是 DataFrame（不应该发生，但做防御性处理）
            raise TypeError(
                f"Expected ICUTable or dict, got {type(base_tables).__name__} "
                f"when loading '{base_name}' for fwd_concept in '{concept_name}'"
            )

        data = base_table.data.copy()
        # 🔧 FIX 2025-03-07: WinTbl 可能带有错误的 value_column 元数据（例如被设成 index 列）
        # 对 fwd_concept 来说应优先从 WinTbl 的实际列中推断值列，否则像 HiRID ett_gcs
        # 这种从 mech_vent 转发再 comp_na 的逻辑会错误地拿 datetime 去比较，最终全为 False。
        if isinstance(base_table, WinTbl):
            id_cols = set(base_table.id_vars or [])
            idx_col = base_table.index_var
            dur_col = base_table.dur_var
            excluded = id_cols | {idx_col, dur_col}
            potential_value_cols = [c for c in data.columns if c not in excluded]
            if base_name in potential_value_cols:
                value_col = base_name
            elif potential_value_cols:
                value_col = potential_value_cols[-1]
            else:
                value_col = base_name
        elif hasattr(base_table, 'value_column') and base_table.value_column:
            value_col = base_table.value_column
        else:
            value_col = base_name

        comp_match = re.search(r"comp_na\(`(.+?)`,\s*(.+?)\)", callback, flags=re.DOTALL)
        if comp_match:
            op_symbol = comp_match.group(1)
            literal = _parse_literal(comp_match.group(2))
            series = data[value_col]
            if op_symbol == "<=":
                # comp_na: NA -> False, 否则根据比较结果
                numeric_series = pd.to_numeric(series, errors="coerce")
                mask = (~numeric_series.isna()) & (numeric_series <= literal)
            elif op_symbol == "==":
                mask = (~series.isna()) & (series.astype(str) == str(literal))
            elif op_symbol == "!=":
                mask = (~series.isna()) & (series.astype(str) != str(literal))
            else:
                raise NotImplementedError(f"Unsupported comparison operator '{op_symbol}'")
        else:
            mask = pd.Series(True, index=data.index)

        if "ts_to_win_tbl" in callback:
            # 🔧 FIX 2025-02-14: Handle WinTbl which uses index_var instead of index_column
            base_idx_col = (base_table.index_var if isinstance(base_table, WinTbl) 
                           else base_table.index_column)
            # 如果 base_table 为空或没有 index_column，返回空的 WinTbl
            if base_idx_col is None or base_table.data.empty:
                # 使用 base_table 的 ID 列（优先），否则使用数据库特定的默认值
                # WinTbl 已在模块顶部导入，不需要重复导入
                
                # 确定数据库特定的默认 ID 列
                db_name = data_source.config.name if hasattr(data_source, 'config') and hasattr(data_source.config, 'name') else 'unknown'
                default_id_cols = _default_id_columns_for_db(db_name)
                
                if isinstance(base_table, WinTbl):
                    id_cols = list(base_table.id_vars) if base_table.id_vars else default_id_cols
                else:
                    id_cols = list(base_table.id_columns) if base_table.id_columns else default_id_cols
                idx_col = base_idx_col if base_idx_col else 'charttime'  # 默认时间列
                # 创建空 DataFrame 并设置正确的 dtype
                empty_win_df = pd.DataFrame(columns=id_cols + [idx_col, "dur_var", concept_name])
                # 设置 index 列为 datetime 类型（即使为空）
                empty_win_df[idx_col] = pd.to_datetime(empty_win_df[idx_col])
                # The same column and unit as the non-empty branch below.
                empty_win_df["dur_var"] = empty_win_df["dur_var"].astype(float)
                empty_win_df[concept_name] = empty_win_df[concept_name].astype(bool)
                from ..table.duration import UNIT_MINUTES, set_dur_var_unit

                set_dur_var_unit(empty_win_df, UNIT_MINUTES)
                return WinTbl(
                    data=empty_win_df,
                    id_vars=id_cols,
                    index_var=idx_col,
                    dur_var="dur_var",
                    # The base table's declared grid; never derived from the rows.
                    interval=getattr(base_table, "interval", None),
                )
            # 使用非贪婪匹配，并支持嵌套括号（如 mins(360L)）
            dur_match = re.search(r"ts_to_win_tbl\(([^)]+\))\)", callback, flags=re.DOTALL)
            if not dur_match:
                # 备用：简单匹配
                dur_match = re.search(r"ts_to_win_tbl\((.+?)\)", callback, flags=re.DOTALL)
            duration = self._parse_interval_expression(dur_match.group(1).strip() if dur_match else "mins(60)")
            # 🔧 FIX 2025-02-13: Keep duration in minutes to match R ricu (not convert to hours)
            # R ricu's ts_to_win_tbl uses mins(360L) which means 360 minutes, not 6 hours
            if isinstance(duration, pd.Timedelta):
                duration_mins = duration.total_seconds() / 60.0  # Convert to minutes, not hours
            else:
                duration_mins = float(duration)
            
            # ricu ts_to_win_tbl sets ``dur_var := win_dur`` on every row, TRUE
            # and FALSE alike (r13gcs: the 2025-02 zero duration for FALSE rows
            # is reverted; the published grid is built by
            # window_expansion.expand_windows_inclusive_any).
            # 🔧 FIX 2025-02-14: Handle WinTbl which uses id_vars/index_var instead of id_columns/index_column
            base_id_cols = list(base_table.id_vars) if isinstance(base_table, WinTbl) else list(base_table.id_columns)
            base_idx_col = base_table.index_var if isinstance(base_table, WinTbl) else base_table.index_column
            win_df = data[base_id_cols + [base_idx_col]].copy()
            # A window opens on the hour of its observation, as every hourly
            # concept does (2026-11-04 audit round 3, R3-05: 88.5% of eICU
            # ett_gcs rows were off the hour).
            if pd.api.types.is_numeric_dtype(win_df[base_idx_col]):
                win_df[base_idx_col] = np.floor(win_df[base_idx_col])
            # 🔧 FIX 2025-02-13: Use 'dur_var' as column name to match R ricu output format
            win_df["dur_var"] = float(duration_mins)
            win_df[concept_name] = mask.values
            # The producer declares its unit: a numeric dur_var without one is
            # refused when the public API expands the windows (eICU ett_gcs,
            # lead-r13 G2 public-API sweep).
            from ..table.duration import UNIT_MINUTES, set_dur_var_unit

            set_dur_var_unit(win_df, UNIT_MINUTES)
            return WinTbl(
                data=win_df,  # No rename needed since we use 'dur_var' directly
                id_vars=base_id_cols,
                index_var=base_idx_col,
                dur_var="dur_var",  # Use 'dur_var' to match R ricu
                # The base table's declared grid; never derived from the rows.
                interval=getattr(base_table, "interval", None),
            )

        # 🔧 FIX 2025-02-13: 当 base_table 是 WinTbl 时，保留 dur_var 列
        # 这修复了 HiRID ett_gcs 返回的结果缺少 dur_var 的问题
        is_win_tbl_source = isinstance(base_table, WinTbl)
        
        # 🔧 FIX 2025-02-14: Use id_vars/index_var for WinTbl
        if is_win_tbl_source:
            cols = list(base_table.id_vars)
            idx_col = base_table.index_var
        else:
            cols = list(base_table.id_columns) if hasattr(base_table, 'id_columns') else []
            idx_col = base_table.index_column if hasattr(base_table, 'index_column') else None
        
        if idx_col:
            cols.append(idx_col)
        
        # 如果是 WinTbl，需要保留 dur_var 列
        dur_col = None
        if is_win_tbl_source and hasattr(base_table, 'dur_var') and base_table.dur_var:
            dur_col = base_table.dur_var
            if dur_col in data.columns and dur_col not in cols:
                cols.append(dur_col)
        
        if comp_match:
            # 有 comp_na 比较
            # 🔧 FIX 2025-02-14: 返回所有行，设置布尔值，而不是过滤
            # R ricu 的 comp_na 函数返回 !is.na(x) & op(x, y)，即返回布尔值不是过滤
            # ett_gcs 应该返回所有 mech_vent 行，每行有 True/False 表示是否 invasive
            result = data[cols].copy()
            result[concept_name] = mask  # 布尔值列：True=满足条件，False=不满足
        else:
            # 没有比较，返回原始值
            cols.append(value_col)
            result = data[cols].rename(columns={value_col: concept_name})

        # 如果源是 WinTbl，返回 WinTbl 格式
        # 🔧 FIX 2025-02-14: Use id_vars for WinTbl
        if is_win_tbl_source and dur_col:
            base_id_cols = list(base_table.id_vars) if isinstance(base_table, WinTbl) else list(base_table.id_columns)
            return WinTbl(
                data=result.reset_index(drop=True),
                id_vars=base_id_cols,
                index_var=idx_col,
                dur_var=dur_col,
                # The base table's declared grid; never derived from the rows.
                interval=getattr(base_table, "interval", None),
            )
        
        # 🔧 FIX 2025-02-14: Use id_vars for WinTbl  
        base_id_cols = list(base_table.id_vars) if isinstance(base_table, WinTbl) else list(base_table.id_columns)
        return ICUTable(
            data=result.reset_index(drop=True),
            id_columns=base_id_cols,
            index_column=idx_col,
            value_column=concept_name,
        )

    @staticmethod
    def _parse_interval_expression(expression: str) -> pd.Timedelta:
        expr = expression.strip()
        match = re.fullmatch(r"([a-zA-Z]+)\((.+)\)", expr)
        if not match:
            raise ValueError(f"Unsupported interval expression '{expression}'")

        unit = match.group(1).lower()
        raw_value = match.group(2).strip()
        
        # 移除 R 语言的整数后缀 'L'（例如 360L -> 360）
        # 注意：R 的 'L' 只是表示整数，不是时间单位
        if raw_value.endswith('L'):
            raw_value = raw_value[:-1]
        
        value = _parse_literal(raw_value)
        if isinstance(value, pd.Timedelta):
            return value
        # 如果value是字符串，尝试解析为数值
        if isinstance(value, str):
            # 移除可能的尾随字符（如括号）
            value = value.strip().rstrip(')')
            # 再次检查 L 后缀
            if value.endswith('L'):
                value = value[:-1]
            try:
                value = float(value)
            except ValueError:
                raise ValueError(f"Cannot parse interval value '{value}' in expression '{expression}'")
        # value是数值，需要加上unit
        if unit in {"min", "mins", "minute", "minutes"}:
            return pd.to_timedelta(value, unit="m")
        if unit in {"hour", "hours"}:
            return pd.to_timedelta(value, unit="h")
        if unit in {"sec", "secs", "second", "seconds"}:
            return pd.to_timedelta(value, unit="s")
        if unit in {"day", "days"}:
            return pd.to_timedelta(value, unit="d")
        raise ValueError(f"Unsupported interval unit '{unit}' in expression '{expression}'")

    def _merge_tables(
        self, tables: Mapping[str, ICUTable], *, relative_axis: bool = False
    ) -> pd.DataFrame:
        from ..table import WinTbl
        all_frames: list = []
        index_column: Optional[str] = None
        id_columns: Optional[List[str]] = None
        validate_row_bearing_axes(tables)
        aligned_index = merge_index_name(tables)
        slice_index, slice_index_dtype = batch_time_axis(
            tables, aligned_index, relative_axis=relative_axis
        )
        aligned_index = aligned_index or slice_index

        for name, table in tables.items():
            frame = table.data.copy()
            # R5 daily estimate is also a first-class requested concept.
            # Its own table owns that value when both outputs are requested.
            if name in {"urine24", "urine24_est", "uo_6h", "uo_12h", "uo_24h"}:
                frame = frame.drop(columns=[c for c in frame if c != name and c in tables])
            if name == "urine24" and "urine24_est" in tables:
                frame = frame.drop(columns=["urine24_est_available_at"], errors="ignore")
            table_index = table.index_var if isinstance(table, WinTbl) else table.index_column
            if not table_index and len(frame) == 0 and slice_index_dtype is not None:
                # An empty batch slice takes the batch's time axis; its raw
                # native time column (never aligned) is not that axis.
                frame = frame.drop(
                    columns=[aligned_index, *(getattr(table, "time_columns", None) or [])],
                    errors="ignore",
                )
                frame[aligned_index] = pd.Series(dtype=slice_index_dtype)
                table_index = aligned_index
                record_empty_index_fill(name)
            if table_index and table_index != aligned_index:
                frame = frame.rename(columns={table_index: aligned_index})
                table_index = aligned_index

            # Handle both ICUTable and WinTbl
            if isinstance(table, WinTbl):
                id_columns = id_columns or list(table.id_vars)
                index_column = index_column or table_index
                expected_id = id_columns or []
                if list(table.id_vars) != expected_id:
                    raise ValueError(
                        "All concepts must share identical identifier columns to merge"
                    )
                if table_index != index_column:
                    raise ValueError(
                        "All concepts must share identical index column to merge"
                    )
            else:
                id_columns = id_columns or list(table.id_columns)
                index_column = index_column or table_index
                expected_id = id_columns or []
                if list(table.id_columns) != expected_id:
                    raise ValueError(
                        "All concepts must share identical identifier columns to merge"
                    )
                if table_index != index_column:
                    raise ValueError(
                        "All concepts must share identical index column to merge"
                    )

            key_cols = expected_id + ([index_column] if index_column else [])
            
            # 确保所有必需的列都存在
            missing_key_cols = [col for col in key_cols if col not in frame.columns]
            if missing_key_cols:
                # 如果缺少关键列，跳过这个表
                logger.warning(f"Table '{name}' lacks key columns {missing_key_cols}; skipping merge")
                continue
            
            if name not in frame.columns:
                # 如果概念值列不存在，检查是否有其他值列
                # 这种情况可能发生在keep_components=True时，回调返回了组件列而不是概念名称列
                value_cols = [col for col in frame.columns if col not in key_cols]
                if not value_cols:
                    logger.warning(f"Table '{name}' has no value column; skipping merge")
                    continue
            
            # 选择要保留的列：ID列 + 时间列 + 所有非关键列（包括概念值列和组件列）
            # 保留所有值列，不仅仅是概念名称列
            # 这对于 keep_components=True 的情况很重要（如 SOFA 组件）
            # 但是要排除单位列（valueuom），因为它会导致合并时的列冲突
            # 单位列通常不需要保留，因为值已经标准化了
            excluded_cols = ['valueuom', 'unit']  # 排除这些列以避免合并冲突
            
            # 处理 MultiIndex 列（当 aggregate=['min', 'max'] 时产生）
            if isinstance(frame.columns, pd.MultiIndex):
                # MultiIndex 列：保留所有非关键列
                # key_cols 是简单字符串，需要匹配 MultiIndex 的第一层
                key_cols_set = set(key_cols)
                excluded_set = set(excluded_cols)
                
                # 选择列：保留第一层不在 key_cols 和 excluded_cols 中的列
                cols_to_keep = [col for col in frame.columns 
                               if col[0] not in key_cols_set and col[0] not in excluded_set]
                # 添加 key_cols（它们是简单列，不是 MultiIndex）
                # 先展平 MultiIndex，然后选择
                frame = frame.copy()
                # 重置列：将 MultiIndex 展平为单层（如 ('pafi', 'min') -> 'pafi_min'）
                if frame.columns.nlevels == 2:
                    frame.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                                    for col in frame.columns.values]
                # 现在 key_cols 和 value_cols 都是简单字符串
                excluded_cols_flat = excluded_cols
                value_cols = [col for col in frame.columns 
                             if col not in key_cols and col not in excluded_cols_flat]
                cols_to_keep = key_cols + value_cols
                frame = frame[cols_to_keep].copy()
            else:
                # 普通列：原有逻辑
                value_cols = [col for col in frame.columns 
                             if col not in key_cols and col not in excluded_cols]
                cols_to_keep = key_cols + value_cols
                frame = frame[cols_to_keep].copy()
            
            # 在设置索引前排序，避免"left keys must be sorted"错误
            frame = frame.set_index(key_cols)

            all_frames.append(frame)

        if not all_frames:
            return pd.DataFrame()

        if len(all_frames) == 1:
            merged = all_frames[0].reset_index()
        else:
            # 🚀 优化: 用 pd.concat(axis=1) 替代 sequential join
            # 单次操作完成所有概念的 outer join，避免 N-1 次 _get_indexer
            try:
                merged = pd.concat(all_frames, axis=1).reset_index()
            except Exception:
                # Fallback: sequential join for edge cases (mismatched index levels)
                merged = all_frames[0]
                for frame in all_frames[1:]:
                    if merged.index.nlevels != frame.index.nlevels:
                        common_keys = [col for col in merged.index.names if col in frame.index.names]
                        merged = merged.reset_index()
                        frame = frame.reset_index()
                        merged = merged.merge(frame, on=common_keys, how='outer')
                        merged = merged.sort_values(common_keys)
                        merged = merged.set_index(common_keys)
                    else:
                        merged = merged.join(frame, how="outer", rsuffix='_dup')
                        merged = merged[[c for c in merged.columns if not c.endswith('_dup')]]
                merged = merged.reset_index()
        return merged

    def _build_cache_key(
        self,
        concept_name: str,
        data_source: ICUDataSource,
        patient_ids: Optional[Iterable[object]],
        interval: Optional[pd.Timedelta],
        align_to_admission: bool,
        aggregator: object,
        kwargs: Dict[str, object],
    ) -> str:
        """Build a cache key for a concept based on all relevant parameters."""
        source_identity = None
        if self.cache_dir is not None and self.use_pickle:
            identify = getattr(data_source, "cache_source_identity", None)
            source_identity = identify(self.cache_dir) if callable(identify) else None
            if source_identity is None:
                # No stable source identity means no cross-call disk reuse.
                return ""
        # Create a dictionary of all parameters that affect the result
        cache_params = {
            "source_identity": source_identity,
            "concept_name": concept_name,
            "database": data_source.config.name if hasattr(data_source.config, 'name') else str(data_source.config),
            "patient_ids": _normalize_patient_ids_for_cache(patient_ids),
            "interval": str(interval) if interval else None,
            "align_to_admission": align_to_admission,
            "aggregator": str(aggregator),
            "kwargs": {k: str(v) for k, v in kwargs.items()},
            "dictionary_signature": self.dictionary_signature,
            "schema_version": self.cache_schema_version,
        }
        if interval is None and cache_params["database"] in {"mimic", "mimic_demo"}:
            # Native derived concepts can also contain cached hourly-netted urine.
            cache_params["native_signed_urine_clock"] = "nanosecond_net_before_projection"
        
        # Serialize and hash the parameters
        serialized = json.dumps(cache_params, sort_keys=True, default=str)
        return hashlib.sha1(serialized.encode("utf-8")).hexdigest()

    def _load_from_disk_cache(
        self,
        concept_name: str,
        data_source: ICUDataSource,
        cache_key: str,
    ) -> Optional[ICUTable]:
        """Load a concept from disk cache if the pickle opt-in was given.

        Note the isinstance check below runs *after* ``pickle.load`` has
        already executed the payload — it documents the expected shape, it
        does not make an untrusted file safe. That is why the opt-in gate is
        in front of it rather than behind it.
        """
        if self.cache_dir is None or not self.use_pickle or not cache_key:
            return None

        try:
            import pickle
            from pathlib import Path

            # Create cache file path. The suffix matches easyicu.api's cache so
            # the two agree on which files carry executable content.
            cache_file = Path(self.cache_dir) / f"{cache_key}.trusted.pkl"
            if not cache_file.exists():
                return None

            # Load from cache
            with open(cache_file, "rb") as f:
                cached_data = pickle.load(f)

            # Verify the cached data is an ICUTable or WinTbl/TsTbl/IdTbl
            if isinstance(cached_data, ICUTable) or hasattr(cached_data, 'data'):
                return cached_data
            logger.warning(
                "Ignoring disk cache entry for concept %r: expected an "
                "ICUTable, found %s",
                concept_name, type(cached_data).__name__,
            )
        except Exception as exc:
            # A miss must not be silent: a corrupt or unreadable cache entry
            # otherwise reads as a cold cache and gets rewritten every call.
            logger.warning(
                "Disk cache read failed for concept %r (%s: %s); recomputing",
                concept_name, type(exc).__name__, exc,
            )

        return None

    def _store_in_disk_cache(
        self,
        concept_name: str,
        data_source: ICUDataSource,
        cache_key: str,
        result: ICUTable,
    ) -> None:
        """Store a concept result in disk cache if the pickle opt-in was given."""
        if self.cache_dir is None or not self.use_pickle or not cache_key:
            return

        try:
            import pickle
            from pathlib import Path

            # Ensure cache directory exists
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

            # Create cache file path
            cache_file = Path(self.cache_dir) / f"{cache_key}.trusted.pkl"

            # Store in cache
            with open(cache_file, "wb") as f:
                pickle.dump(result, f)

        except Exception as exc:
            logger.warning(
                "Disk cache write failed for concept %r (%s: %s); continuing "
                "without caching",
                concept_name, type(exc).__name__, exc,
            )

    def _expand_dependencies(self, requested: List[str]) -> List[str]:
        """Return dependency-closed list of concept names."""
        ordered: List[str] = []
        seen: set[str] = set()

        def visit(name: str) -> None:
            if name in seen:
                return
            if name not in self.dictionary:
                raise KeyError(f"Concept '{name}' not present in dictionary")
            seen.add(name)
            definition = self.dictionary[name]
            for dep in definition.depends_on:
                visit(dep)
            ordered.append(name)

        for concept in requested:
            visit(concept)
        return ordered

    def _ensure_concept_loaded(
        self,
        concept_name: str,
        data_source: ICUDataSource,
        aggregators: Dict[str, object],
        patient_ids: Optional[Iterable[object]],
        verbose: bool,
        interval: pd.Timedelta,
        align_to_admission: bool,
        kwargs: Dict[str, object],
        _skip_concept_cache: bool = False,  # 🔧 跳过概念缓存
        availability_context: Optional[_AvailabilityLoadContext] = None,
    ) -> ICUTable:
        # 🚀 优化：增强概念数据缓存（避免重复加载相同概念，如urine、vaso_ind、pafi）
        # 🔧 使用统一的 hash 函数，确保 list 和 dict 形式得到相同的 hash
        # BEGIN NEE OPTION
        option = kwargs.pop("norepi_equiv_definition", None)
        kwargs.pop("norepi_option_digest", None)
        if concept_name == "norepi_equiv" and option is not None:
            from .definition_identity import norepi_option_digest

            kwargs["norepi_equiv_definition"] = option
            kwargs["norepi_option_digest"] = norepi_option_digest()
        # END NEE OPTION
        patient_ids_hash = _compute_patient_ids_hash(patient_ids)
        agg_value = aggregators.get(concept_name, "auto")
        if agg_value in (None, "auto"):
            definition = self.dictionary.get(concept_name)
            if definition and definition.aggregate is not None:
                agg_value = definition.aggregate
        
        # 🔥 关键优化: 扩展缓存键包含kwargs中的关键参数，确保不同配置不会混淆
        # 但对于子概念（如vaso_ind），kwargs通常相同，所以可以安全缓存
        # 🔧 修复: 对不可哈希的值（如list）转换为字符串
        def _hashable_kwargs_items(kw):
            for k, v in sorted(kw.items()):
                # Error-handling policy does not alter a successfully loaded
                # concept's value. Recursive parents add this flag internally;
                # including it in the key made the same requested child miss
                # both the bounded cache and the request-local zero-copy map.
                if k == "_allow_missing_concept":
                    continue
                try:
                    hash(v)
                    yield (k, v)
                except TypeError:
                    yield (k, str(v))
        cache_kwargs = tuple(_hashable_kwargs_items(kwargs)) if kwargs else ()
        kwargs_hash = hash(frozenset(cache_kwargs)) if cache_kwargs else 0
        concept_cache_key = (concept_name, patient_ids_hash, str(interval), str(agg_value), kwargs_hash)
        raw_cache_scope = self._raw_cache_scope(kwargs)

        if not _skip_concept_cache:
            active_result = self._active_requested_result(
                concept_name,
                concept_cache_key,
            )
            if active_result is not None:
                return active_result
        
        # 🔧 如果 _skip_concept_cache=True，跳过所有缓存检查和缓存写入
        # 这用于回调内部加载概念，避免污染主缓存
        if not _skip_concept_cache:
            with self._cache_lock:
                # 检查增强的概念数据缓存
                if concept_cache_key in self._concept_data_cache:
                    if verbose and logger.isEnabledFor(logging.DEBUG):
                        logger.debug("✨ Loaded concept '%s' from the memory cache (enhanced-cache hit)", concept_name)
                    # � 缓存中已存储独立副本（在路径D存入时copy），返回时无需再次copy
                    # 调用方如需修改，应自行copy（如_to_r_format已自己copy）
                    cached = self._concept_data_cache[concept_cache_key]
                    self._cache_touch('data', concept_cache_key)
                    self._remember_active_requested_result(
                        concept_name,
                        concept_cache_key,
                        cached,
                    )
                    return cached
                
                # �🚀🚀 关键优化：如果原始数据已存在于 _raw_concept_cache，
                # 直接从缓存中获取并应用当前的 interval/aggregate，避免重复读取数据库！
                # 这解决了 dopa_dur 在 vaso_ind、sofa_cardio、dopa60 中被重复加载的问题
                is_simple_aggregator = agg_value in (None, False, "auto") or isinstance(agg_value, str)
                # 🔧 FIX: 特定聚合器 (min/max/sum 等) 不应退回到 None/auto 缓存
                # 否则 pafi 请求 po2(min) 会命中批量加载缓存的 po2(median)
                _is_specific_agg = isinstance(agg_value, str) and agg_value not in (None, "auto")
                raw_cached, raw_grid = None, self._RAW_GRID_UNKNOWN
                if is_simple_aggregator:
                    raw_cached, raw_grid = self._raw_cache_lookup(
                        concept_name,
                        patient_ids_hash,
                        aggregator=agg_value,
                        allow_aggregated=not _is_specific_agg,
                        cache_scope=raw_cache_scope,
                    )
                # The raw key carries no grid: a sub-concept cached on its parent's
                # grid (vaso_ind loads other_vaso per minute) must not answer a
                # request on another grid, or the result depends on request order.
                # A time-indexed entry with no declared grid (a native WinTbl,
                # or the ungridded legacy load) is a mismatch too: the cold path
                # expands and aggregates it on the requested grid, so returning
                # it would make the rows depend on whether the cache was warm
                # (Codex delta4 D4-NATIVE-CACHE). The reverse holds too: an
                # ungridded request is not answered by a gridded entry
                # (B-CACHE-REVERSE). Tables without a time index (id tables)
                # carry no grid and are reused.
                if not self._raw_entry_serves(raw_cached, raw_grid, interval):
                    raw_cached = None
                if raw_cached is not None:
                    if hasattr(raw_cached, 'copy'):
                        raw_cached = raw_cached.copy()
                    if verbose and logger.isEnabledFor(logging.DEBUG):
                        logger.debug("🚀 Rebuilt concept '%s' from the raw cache (interval=%s, agg=%s)", concept_name, interval, agg_value)
                    
                    # 应用聚合（如果需要）
                    if agg_value not in (None, False, "auto"):
                        # 🚀 PERF: 如果缓存命中是精确的聚合方式匹配，数据已经聚合完毕，
                        # 跳过冗余的 groupby().agg()（94K 患者下节省 ~30s）
                        exact_key = self._raw_cache_key(
                            concept_name,
                            patient_ids_hash,
                            agg_value,
                            raw_cache_scope,
                        )
                        if exact_key in self._raw_concept_cache:
                            result = raw_cached
                        else:
                            result = self._apply_aggregation_to_icutable(
                                raw_cached, concept_name, interval, agg_value
                            )
                    else:
                        result = raw_cached
                    
                    # 缓存处理后的结果
                    self._bounded_cache_store('data', concept_cache_key, result)
                    self._remember_active_requested_result(
                        concept_name,
                        concept_cache_key,
                        result,
                    )
                    return result
                
                # �🔧 FIX: 移除旧的简单缓存和概念缓存回退逻辑
                # 这些旧缓存不区分聚合方式，导致错误的缓存命中
                # 例如：safi 内部用 min 聚合加载 o2sat，缓存后
                # 独立加载 o2sat（应该用默认聚合）会错误地命中这个缓存
                # 只使用 _concept_data_cache（包含完整的聚合信息）
                # 线程安全的循环依赖检测
                inflight = self._get_inflight()
                if concept_name in inflight:
                    raise RuntimeError(f"Circular dependency detected for concept '{concept_name}'")
                inflight.add(concept_name)
        else:
            # 跳过缓存模式也需要设置 inflight 以检测循环依赖
            with self._cache_lock:
                inflight = self._get_inflight()
                if concept_name in inflight:
                    raise RuntimeError(f"Circular dependency detected for concept '{concept_name}'")
                inflight.add(concept_name)

        definition = self.dictionary[concept_name]

        # 🔧 FIX 2026-03-09: For recursive concepts (like sofa_cardio), skip pre-loading
        # dependencies that are also sub_concepts. These will be loaded later by the
        # recursive concept callback with the CORRECT per-sub-concept aggregation
        # (e.g., map→min, dopa60→max). Pre-loading them here with 'auto' (median)
        # pollutes _raw_concept_cache, causing the later min/max reload to re-aggregate
        # already-aggregated data (one value per hour), effectively losing the min/max.
        skip_deps = set()
        if definition.sub_concepts and definition.callback:
            # This is a recursive concept with a callback; sub_concepts will be loaded
            # by _load_recursive_concept with the correct aggregation from definition.aggregate
            skip_deps = set(definition.sub_concepts)

        for dependency in definition.depends_on:
            if dependency in skip_deps:
                continue
            self._ensure_concept_loaded(
                dependency,
                data_source,
                aggregators,
                patient_ids,
                verbose,
                interval,
                align_to_admission,
                kwargs,
                _skip_concept_cache=_skip_concept_cache,  # 传递跳过缓存标志
                availability_context=availability_context,
            )

        cache_key = self._build_cache_key(
            concept_name,
            data_source,
            patient_ids,
            interval,
            align_to_admission,
            agg_value,
            kwargs,
        )

        # 🔧 如果 _skip_concept_cache=True，跳过磁盘缓存
        if not _skip_concept_cache:
            disk_hit = self._load_from_disk_cache(concept_name, data_source, cache_key)
            if disk_hit is not None:
                with self._cache_lock:
                    self._bounded_cache_store('concept', concept_name, disk_hit)
                    self._bounded_cache_store('data', concept_cache_key, disk_hit, charge_bytes=0)
                    self._get_inflight().discard(concept_name)
                # Return a copy to prevent caller from corrupting cached data
                if hasattr(disk_hit, 'copy'):
                    disk_hit = disk_hit.copy()
                self._remember_active_requested_result(
                    concept_name,
                    concept_cache_key,
                    disk_hit,
                )
                return disk_hit

        try:
            result = self._load_single_concept(
                concept_name,
                data_source,
                aggregator=agg_value,
                patient_ids=patient_ids,
                verbose=verbose,
                interval=interval,
                align_to_admission=align_to_admission,
                availability_context=availability_context,
                **kwargs,
            )
            
            # CRITICAL: Expand WinTbl to time series if interval is specified
            # This must happen after loading but before caching, so all concepts
            # (including those without sub_concepts) get expanded
            # NOTE: Do NOT expand win_tbl target concepts here — they need to stay WinTbl
            # for callbacks that check isinstance(table, WinTbl). Expansion for top-level
            # r_compatible loading happens in load_concepts_enhanced at the return path.
            from ..table import WinTbl
            
            definition = self.dictionary.get(concept_name)
            _cls = getattr(definition, 'class_name', None) if definition else None
            _cls_list = _cls if isinstance(_cls, list) else ([_cls] if _cls else ['num_cncpt'])
            _is_true_win_tbl_class = any(c in ('lgl_cncpt', 'fct_cncpt') for c in _cls_list)
            is_win_tbl_target = (
                definition is not None
                and getattr(definition, 'target', 'ts_tbl') == 'win_tbl'
                and _is_true_win_tbl_class
            )
            
            # Point rows of a concept whose other sources are windows (MIMIC-III
            # CareVue beside MetaVision) travel as ``_ts_source_rows``; they
            # must survive when no window row exists (2026-11-04 audit round 3,
            # M NEW-2: CareVue-only stays had no other_vaso at all).
            _pending_ts_rows = getattr(result, '_ts_source_rows', None) if isinstance(result, WinTbl) else None
            _has_ts_rows = _pending_ts_rows is not None and not _pending_ts_rows.empty
            if isinstance(result, WinTbl) and interval is not None and (not result.data.empty or _has_ts_rows) and not is_win_tbl_target:
                idx_col = result.index_var
                dur_col = result.dur_var
                id_cols = result.id_vars
                
                if idx_col and dur_col and idx_col in result.data.columns and dur_col in result.data.columns:
                    if verbose:
                        logger.info("   Expanding WinTbl '%s' to a time series (interval=%s)", concept_name, interval)

                    # 扩展窗口到时间序列 (vectorized; replaces an iterrows loop that
                    # ran ~270x slower on a 100k-row WinTbl).
                    # Match the recursive resolver path and R ricu: compute
                    # the final endpoint from raw start + duration, then place
                    # the window on the requested grid.
                    # 🔧 FIX 2026-03-13 also preserved: only ``concept_name`` is copied as
                    # the value column; extra WinTbl columns (stop, doseunit, …) are
                    # dropped here so value_column detection downstream is unambiguous.
                    interval_hours = interval.total_seconds() / 3600.0
                    if result.data.empty:
                        expanded_df = pd.DataFrame(columns=[*id_cols, idx_col, concept_name])
                    else:
                        expanded_df = _expand_wintbl_vectorized(
                            result.data,
                            idx_col=idx_col,
                            dur_col=dur_col,
                            id_cols=list(id_cols),
                            value_columns=[concept_name] if concept_name in result.data.columns else [],
                            interval_hours=interval_hours,
                            end_mode="raw",
                        )
                    

                    
                    # 🔧 FIX 2026-03-11: Incorporate TsTbl source rows (from sources without dur_var)
                    # These were saved in _load_single_concept when combining WinTbl + TsTbl sources
                    ts_rows = getattr(result, '_ts_source_rows', None)
                    if ts_rows is not None and not ts_rows.empty:
                        # Drop dur_var from TsTbl rows (it's all NaN) and align columns
                        ts_rows = ts_rows.drop(columns=[dur_col], errors='ignore')
                        combined_parts = [expanded_df, ts_rows] if not expanded_df.empty else [ts_rows]
                        expanded_df = pd.concat(combined_parts, ignore_index=True)
                    
                    if not expanded_df.empty:
                        # Aggregate by (id, time) using median — matches R ricu's stats::aggregate
                        group_cols = [c for c in id_cols if c in expanded_df.columns] + [idx_col]
                        val_cols = [c for c in expanded_df.columns if c not in group_cols]
                        # Ensure numeric columns for median aggregation
                        for vc in val_cols:
                            if not pd.api.types.is_numeric_dtype(expanded_df[vc]):
                                expanded_df[vc] = pd.to_numeric(expanded_df[vc], errors='coerce')
                        if val_cols:
                            expanded_df = expanded_df.groupby(group_cols, dropna=False)[val_cols].median().reset_index()
                        
                        # 转换为 ICUTable — use concept_name as value_column
                        from ..table import ICUTable
                        result = ICUTable(
                            data=expanded_df,
                            id_columns=id_cols,
                            index_column=idx_col,
                            value_column=concept_name if concept_name in expanded_df.columns else None,
                            unit_column=None,
                            time_columns=[],
                        )
                        if verbose:
                            logger.info("   ✅ Expansion finished: %d rows", len(expanded_df))
            
            # 🔧 FIX 2026-02: 对于 target='id_tbl' 的概念（如 height, weight），
            # 需要聚合到每个患者只有一行。R ricu 使用 median 作为数值类型的默认聚合。
            # 参考：ricu/R/tbl-utils.R aggregate.id_tbl 和 ricu/R/concept-load.R load_concepts.num_cncpt
            definition = self.dictionary.get(concept_name)
            if definition and getattr(definition, 'target', None) == 'id_tbl':
                from ..table import ICUTable as ICUTableClass
                if isinstance(result, ICUTableClass) and not result.data.empty:
                    df = result.data
                    id_cols = list(result.id_columns)
                    value_col = result.value_column or concept_name
                    
                    if value_col in df.columns and id_cols:
                        # R ricu aggregate.id_tbl: numeric -> median, logical -> any,
                        # character -> first, from the declared value kind.
                        from .value_kind import declared_value_kind, default_aggregate

                        agg_func = default_aggregate(
                            declared_value_kind(definition, database=getattr(data_source.config, "name", "")),
                            nullable_status=any(
                                _is_nullable_status_source(concept_name, src)
                                for src in definition.for_data_source(data_source.config)
                            ),
                        )
                        
                        # 聚合到每个患者一行
                        agg_df = df.groupby(id_cols, as_index=False).agg({value_col: agg_func})
                        if concept_name in _C565_RENAL_HISTORY_FIELDS:
                            agg_df.attrs.update(df.attrs)
                        
                        if verbose:
                            logger.info("   📊 Aggregated id_tbl concept '%s': %d rows -> %d rows (agg=%s)", 
                                       concept_name, len(df), len(agg_df), agg_func)
                        
                        result = ICUTableClass(
                            data=agg_df,
                            id_columns=id_cols,
                            index_column=None,  # id_tbl 没有时间列
                            value_column=value_col,
                            unit_column=None,
                            time_columns=[],
                        )
                        
            # The separately registered interval-peak definition has its own route.
            if (
                concept_name in _BOUNDED_COMPUTED_OUTPUTS
                and "norepi_equiv_definition" not in kwargs
                and result is not None
                and concept_name in result.data
            ):
                from .sicdb_sources import source_definition

                effective = source_definition(definition, data_source.config.name)
                values = result.data[concept_name]
                outside = pd.Series(False, index=values.index)
                if effective.minimum is not None:
                    outside |= values.lt(effective.minimum).fillna(False)
                if effective.maximum is not None:
                    outside |= values.gt(effective.maximum).fillna(False)
                if outside.any():
                    result.data = result.data.loc[~outside]

        except Exception:
            with self._cache_lock:
                self._get_inflight().discard(concept_name)
            raise

        if availability_context is not None:
            set_table_availability(result, _build_availability_record(
                concept_name=concept_name,
                definition=definition,
                database=availability_context.database,
                table=result,
                availability_context=availability_context,
            ))

        # 🔧 如果 _skip_concept_cache=True，跳过缓存写入
        if not _skip_concept_cache:
            self._store_in_disk_cache(concept_name, data_source, cache_key, result)

            with self._cache_lock:
                # 🔧 FIX: 缓存写入使用共享引用（不 copy）
                # 缓存会在顶层调用结束后清除，不需要防护性 copy
                # 读取时再 copy，节省内存
                # (charge_bytes=0: 同一对象随后按全额记入 raw 缓存预算)
                self._bounded_cache_store('data', concept_cache_key, result, charge_bytes=0)

                # 🚀 同时存入 _raw_concept_cache，供回调函数使用
                # 共享同一个引用，避免重复内存开销
                # 🔧 FIX 2026-03-10: Include aggregator in key to prevent cross-aggregation pollution
                self._store_raw_concept_cache(
                    concept_name,
                    patient_ids_hash,
                    result,
                    aggregator=agg_value,
                    store_legacy=(
                        raw_cache_scope is None
                        and interval is None
                        and agg_value in (None, False, "auto")
                    ),
                    cache_scope=raw_cache_scope,
                    grid=interval,
                )
                
                self._get_inflight().discard(concept_name)
        else:
            # 仅清除 inflight 标记
            with self._cache_lock:
                self._get_inflight().discard(concept_name)
        if not _skip_concept_cache:
            self._remember_active_requested_result(
                concept_name,
                concept_cache_key,
                result,
            )
        return result

    def _apply_aggregation_to_icutable(
        self,
        table: ICUTable,
        concept_name: str,
        interval: Optional[pd.Timedelta],
        aggregator: object,
    ) -> ICUTable:
        """从原始 ICUTable 应用聚合，返回新的 ICUTable。
        
        这个方法用于从 _raw_concept_cache 重建处理后的数据，
        避免重复读取数据库。
        
        Args:
            table: 原始 ICUTable
            concept_name: 概念名称
            interval: 时间间隔
            aggregator: 聚合方式
            
        Returns:
            处理后的 ICUTable
        """
        frame = table.data.copy()
        # 🔧 FIX 2026-02-06: Support both ICUTable (.id_columns) and WinTbl/TsTbl (.id_vars)
        if hasattr(table, 'id_vars'):
            id_columns = list(table.id_vars)
            index_column = getattr(table, 'index_var', None)
            unit_column = None
            value_column = None
        else:
            id_columns = list(table.id_columns)
            index_column = table.index_column
            unit_column = table.unit_column
            value_column = table.value_column
        
        # 如果不需要聚合，直接返回副本
        # "auto" 也表示不聚合（让后续流程决定）
        if aggregator in (None, False, "auto"):
            return ICUTable(
                data=frame,
                id_columns=id_columns,
                index_column=index_column,
                value_column=value_column,
                unit_column=unit_column,
            )
        
        # 应用聚合
        aggregated_frame = self._apply_aggregation(
            frame,
            concept_name if concept_name in frame.columns else (value_column or concept_name),
            id_columns,
            index_column,
            unit_column,
            aggregator,
        )
        
        # 🔧 FIX 2025-01-31: Handle empty tables gracefully
        # When the original table is empty (e.g., dopa_dur for HiRID), 
        # don't try to use concept_name as value_column if it doesn't exist
        final_value_column = value_column
        if value_column and value_column in aggregated_frame.columns:
            final_value_column = value_column
        elif concept_name in aggregated_frame.columns:
            final_value_column = concept_name
        else:
            # For empty tables, keep value_column as None
            final_value_column = None
        
        return ICUTable(
            data=aggregated_frame,
            id_columns=id_columns,
            index_column=index_column,
            value_column=final_value_column,
            unit_column=unit_column if unit_column and unit_column in aggregated_frame.columns else None,
        )

    def _apply_aggregation(
        self,
        frame: pd.DataFrame,
        concept_name: str,
        id_columns: List[str],
        index_column: Optional[str],
        unit_column: Optional[str],
        aggregator: object,
    ) -> pd.DataFrame:
        # 🚀 CRITICAL FIX for norepi_rate: WinTbl expand before aggregation
        # R ricu does: aggregate(expand(...)), but easyicu was skipping expand
        # 
        # Check if this is WinTbl-style data (has endtime/duration)
        # and needs to be expanded before aggregation
        has_endtime = 'endtime' in frame.columns
        has_duration = 'duration' in frame.columns
        
        if (has_endtime or has_duration) and index_column and aggregator not in (None, False):
            # This is WinTbl data that needs expansion to time series
            from ..io.ts_utils import expand
            
            # Determine end column
            end_col = 'duration' if has_duration else 'endtime'
            
            # Determine step size (default 1 hour for ICU data)
            step_size = pd.Timedelta(hours=1)
            
            # Determine columns to keep (value columns + unit if present)
            keep_vars = [concept_name] if concept_name in frame.columns else []
            if unit_column and unit_column in frame.columns:
                keep_vars.append(unit_column)
            
            # Additional value columns (not ID, not time, not end, not unit)
            excluded = set(id_columns + [index_column, end_col])
            if unit_column:
                excluded.add(unit_column)
            value_cols = [col for col in frame.columns 
                         if col not in excluded and col != concept_name]
            keep_vars.extend(value_cols)
            
            # Expand windows to hourly time series
            try:
                frame = expand(
                    frame,
                    start_var=index_column,
                    end_var=end_col,
                    step_size=step_size,
                    id_cols=id_columns,
                    keep_vars=keep_vars,
                )
                # After expand, index_column becomes the time column (no more endtime/duration)
            except Exception as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(f"Failed to expand WinTbl data for {concept_name}: {e}")
                # Continue without expansion
        
        key_cols = [col for col in id_columns if col]
        if index_column:
            key_cols.append(index_column)

        if not key_cols:
            return frame

        # Check if concept_name column exists, if not try to find it
        if concept_name not in frame.columns:
            # Try to find the value column - could be from callback result
            value_cols = [col for col in frame.columns if col not in key_cols and col != unit_column]
            if value_cols:
                concept_name = value_cols[0]  # Use first non-key column as concept value
        
        if concept_name not in frame.columns:
            # Still not found, return frame as-is
            return frame
        
        agg_value = self._resolve_aggregator(frame[concept_name], aggregator)
        agg_spec: MutableMapping[str, object] = {concept_name: agg_value}

        if unit_column and unit_column in frame.columns:
            agg_spec[unit_column] = "first"

        grouped = frame.groupby(key_cols, dropna=False, as_index=False)
        aggregated = grouped.agg(agg_spec)
        
        # Flatten MultiIndex columns if any (from multiple aggregation functions)
        if isinstance(aggregated.columns, pd.MultiIndex):
            # Flatten: keep last level if it's meaningful, otherwise join
            new_columns = []
            for col in aggregated.columns:
                if isinstance(col, tuple):
                    # Join tuple elements, skipping empty strings
                    parts = [str(c) for c in col if c and str(c).strip()]
                    new_col = '_'.join(parts) if parts else concept_name
                    new_columns.append(new_col)
                else:
                    new_columns.append(str(col))
            aggregated.columns = new_columns
            # If concept_name is not in columns, try to find it
            if concept_name not in aggregated.columns:
                # Look for column that contains concept_name
                for col in aggregated.columns:
                    if concept_name.lower() in col.lower():
                        aggregated = aggregated.rename(columns={col: concept_name})
                        break

        ordered_cols = key_cols + [concept_name]
        if unit_column and unit_column in aggregated.columns:
            ordered_cols.append(unit_column)
        
        # Ensure all ordered_cols exist
        ordered_cols = [col for col in ordered_cols if col in aggregated.columns]

        return aggregated.loc[:, ordered_cols]

    @staticmethod
    def _resolve_aggregator(series: pd.Series, aggregator: object) -> object:
        if aggregator in (None, "auto"):
            return _default_aggregator_for_dtype(series)
        return aggregator

    @staticmethod
    def _normalise_aggregators(
        aggregate: Optional[Union[str, bool, Mapping[str, object]]],
        names: List[str],
    ) -> Dict[str, object]:
        if aggregate is None:
            return {name: "auto" for name in names}

        if not isinstance(aggregate, Mapping):
            return {name: aggregate for name in names}

        result: Dict[str, object] = {}
        for name in names:
            result[name] = aggregate.get(name, aggregate.get("*", "auto"))
        return result

    def _to_r_format(self, icu_table: ICUTable, concept_name: str, interval_hours: float = 1.0) -> pd.DataFrame:
        """
        将ICUTable转换为ricu.R兼容的格式

        Args:
            icu_table: ICUTable对象
            concept_name: 概念名称
            interval_hours: 时间间隔（小时），用于窗口展开

        Returns:
            ricu.R格式的DataFrame（只包含ID列、charttime和概念值列，静态数据只包含ID列和概念值列）
        """
        frame = icu_table.data.copy()

        # 识别静态数据（无时间列的概念）
        is_static_data = (
            icu_table.index_column is None or
            icu_table.index_column not in frame.columns or
            concept_name in ['age', 'sex', 'height', 'weight', 'bmi']  # 强制将这些识别为静态数据
        )

        if is_static_data:
            # 静态数据（如age, sex）: 返回ID列和概念值列
            if len(frame) == 0:
                return pd.DataFrame(columns=[concept_name])

            # 构建结果列：ID列 + 概念值列
            result_cols = []
            
            # 添加ID列
            for id_col in icu_table.id_columns:
                if id_col in frame.columns:
                    result_cols.append(id_col)
            
            # 添加概念值列
            if concept_name in frame.columns:
                result_cols.append(concept_name)
            elif icu_table.value_column and icu_table.value_column in frame.columns:
                # 重命名值列为概念名
                frame = frame.rename(columns={icu_table.value_column: concept_name})
                result_cols.append(concept_name)
            
            if not result_cols:
                return pd.DataFrame(columns=[concept_name])
            
            # 返回所有行（ricu格式保留所有匹配的行）
            return frame[result_cols].copy()
        else:
            # 时间序列数据: 只返回charttime和概念值列
            time_col = icu_table.index_column

            # 如果没有index_column，尝试识别时间列
            if time_col is None:
                possible_time_cols = [col for col in frame.columns if any(time_key in col.lower() for time_key in ['charttime', 'time', 'timestamp', 'measuredat', 'observationoffset'])]
                if possible_time_cols:
                    time_col = possible_time_cols[0]

            # 如果仍然没有时间列，但有数据，创建一个默认时间列
            if time_col is None and len(frame) > 0:
                frame = frame.copy()
                frame['charttime'] = range(len(frame))
                time_col = 'charttime'

            if time_col is None:
                # 如果真的没有时间列，返回只有概念值的数据框
                value_cols = [col for col in frame.columns if col not in icu_table.id_columns]
                if concept_name in value_cols:
                    return frame[[concept_name]]
                elif value_cols:
                    return frame[value_cols[0]].to_frame()
                else:
                    return pd.DataFrame(columns=[concept_name])

            value_cols = [col for col in frame.columns if col not in icu_table.id_columns + [time_col]]

            # 构建ricu.R格式 - 🔧 FIX: 也需要包含ID列，否则无法合并
            # ricu.R 的时间序列格式: ID列 + 时间列 + 值列
            result_cols = []
            
            # 添加ID列
            id_col_name = None
            for id_col in icu_table.id_columns:
                if id_col in frame.columns:
                    result_cols.append(id_col)
                    id_col_name = id_col
            
            # 添加时间列
            result_cols.append(time_col)

            # 添加概念值列（优先使用concept_name，否则使用第一个值列）
            value_col_name = None
            if concept_name in value_cols:
                result_cols.append(concept_name)
                value_col_name = concept_name
            elif value_cols:
                result_cols.append(value_cols[0])
                value_col_name = value_cols[0]

            from ..concept_output_sources import SOURCE_ITEM_OUTPUT_COLUMNS, SPECIMEN_STATUS_OUTPUT_COLUMNS

            result_cols.extend(SOURCE_ITEM_OUTPUT_COLUMNS.get(concept_name, ()))
            result_cols.extend(SPECIMEN_STATUS_OUTPUT_COLUMNS.get(concept_name, ()))
            # 确保只返回需要的列
            available_cols = [col for col in result_cols if col in frame.columns]
            result = frame[available_cols].copy()

            # 🔧 FIX: 窗口概念展开
            # 检查是否是窗口概念（如 mech_vent, vent_ind, supp_o2 等）
            if concept_name in compat.WINDOW_CONCEPTS or concept_name.endswith('_rate'):
                # 检查是否有结束时间或持续时间列
                endtime_col = None
                duration_col = None
                
                # 查找结束时间列
                for candidate in ['endtime', 'stop', 'end_time', 'end']:
                    if candidate in frame.columns:
                        endtime_col = candidate
                        break
                
                # 查找持续时间列
                for candidate in ['dur_var', 'duration', 'dur', 'durationhours']:
                    if candidate in frame.columns:
                        duration_col = candidate
                        break
                
                # 如果有结束时间或持续时间，进行展开
                if endtime_col is not None or duration_col is not None:
                    # 准备展开数据
                    expand_df = result.copy()
                    
                    # 添加结束时间列（如果存在）
                    if endtime_col is not None and endtime_col not in expand_df.columns:
                        expand_df[endtime_col] = frame[endtime_col]
                    
                    # 添加持续时间列（如果存在）
                    if duration_col is not None and duration_col not in expand_df.columns:
                        expand_df[duration_col] = frame[duration_col]
                    
                    # 标准化列名用于展开函数
                    rename_map = {}
                    if id_col_name and id_col_name != 'id':
                        rename_map[id_col_name] = 'id'
                    if time_col != 'time':
                        rename_map[time_col] = 'time'
                    if value_col_name and value_col_name != concept_name:
                        rename_map[value_col_name] = concept_name
                    
                    if rename_map:
                        expand_df = expand_df.rename(columns=rename_map)
                    
                    # 调用窗口展开函数
                    expanded = compat.expand_interval_rows(
                        expand_df,
                        concept_name,
                        id_col='id',
                        time_col='time',
                        value_col=concept_name,
                        endtime_col=endtime_col if endtime_col else 'endtime',
                        duration_col=duration_col if duration_col else 'duration',
                        interval_hours=interval_hours,
                    )
                    
                    # 恢复原始列名
                    reverse_map = {v: k for k, v in rename_map.items()}
                    if reverse_map:
                        expanded = expanded.rename(columns=reverse_map)
                    
                    return expanded

            # 对于AUMC等数据库，保持原始时间列名称以支持ricu.R兼容性
            # 不强制重命名为charttime，让验证工具识别原始列名

            return result

    @staticmethod
    def _publish_inclusive_any_windows(
        tables: MutableMapping[str, object],
        names: Iterable[str],
        interval: Optional[pd.Timedelta],
    ) -> None:
        """Replace requested ricu-grid window concepts by their hourly table."""

        from .window_expansion import (
            INCLUSIVE_ANY_WINDOW_CONCEPTS,
            publish_inclusive_any_window,
        )

        interval_hours = 1.0
        if interval is not None and hasattr(interval, "total_seconds"):
            interval_hours = interval.total_seconds() / 3600.0
        elif isinstance(interval, (int, float)) and interval > 0:
            interval_hours = float(interval)
        for name in names:
            table = tables.get(name)
            if name in INCLUSIVE_ANY_WINDOW_CONCEPTS and table is not None:
                tables[name] = publish_inclusive_any_window(table, name, interval_hours)

    def _to_r_format_merged(self, merged_df: pd.DataFrame, concept_names: List[str]) -> pd.DataFrame:
        """
        将合并后的DataFrame转换为ricu.R兼容的格式

        Args:
            merged_df: 合并后的DataFrame
            concept_names: 概念名称列表

        Returns:
            ricu.R格式的DataFrame
        """
        frame = merged_df.reset_index()

        # 识别时间列和ID列 - 包含所有可能的时间列名称
        time_cols = [col for col in frame.columns if any(time_key in col.lower() for time_key in ['charttime', 'time', 'timestamp', 'measuredat', 'observationoffset', 'labresultoffset'])]
        [col for col in frame.columns if any(id_key in col.lower() for id_key in ['id', 'stay_id', 'subject_id', 'patient'])]

        # 选择ricu.R需要的列
        result_cols = []

        # 添加时间列
        if time_cols:
            result_cols.append(time_cols[0])  # 使用第一个时间列

        # 添加概念值列
        for concept_name in concept_names:
            if concept_name in frame.columns:
                result_cols.append(concept_name)

        # 过滤并重命名
        if result_cols:
            result = frame[result_cols].copy()
            # 重命名时间列为charttime
            if time_cols:
                result = result.rename(columns={time_cols[0]: 'charttime'})
            return result
        else:
            return frame

    def _to_r_format_merged_enhanced(
        self, 
        tables: Mapping[str, ICUTable], 
        concept_names: List[str],
        interval: Optional[pd.Timedelta] = None,
        data_source: Optional['ICUDataSource'] = None,  # 🔧 FIX 2025-01-31: 添加数据源参数
        materialize_missing_concepts: bool = True,
        consume_sources: bool = False,
    ) -> pd.DataFrame:
        """
        将多个概念表以ricu风格合并，实现完整的时间网格对齐和窗口展开
        
        这是增强版本，直接在原始tables上操作，实现：
        1. 窗口型概念的时间展开（mech_vent, *_rate等）
        2. 统一时间网格构建
        3. 所有概念对齐到网格
        4. 静态概念填充
        
        Args:
            tables: 概念名称到ICUTable的映射
            concept_names: 概念名称列表（保持顺序）
            interval: 时间间隔，默认1小时
            data_source: 数据源，用于确定默认ID列
            consume_sources: 内部顶层提取路径在所有概念均加载完毕后可转移
                输入帧所有权并清除不再需要的 resolver/data-source 缓存。默认
                ``False``，因此直接调用该兼容方法不会改变传入映射。
            
        Returns:
            ricu风格的宽格式DataFrame
        """
        interval_hours = 1.0
        if interval is not None:
            if hasattr(interval, 'total_seconds'):
                interval_hours = interval.total_seconds() / 3600.0
            elif isinstance(interval, (int, float)):
                interval_hours = float(interval)
            else:
                interval_hours = 1.0
        
        # 🔧 FIX 2025-01-31: 根据数据源确定默认ID列
        default_id_col = 'stay_id'
        db_name = ''
        if data_source is not None and hasattr(data_source, 'config'):
            db_name = getattr(data_source.config, 'name', '')
            if db_name in ['eicu', 'eicu_demo']:
                default_id_col = 'patientunitstayid'
            elif db_name == 'aumc':
                default_id_col = 'admissionid'
            elif db_name == 'hirid':
                default_id_col = 'patientid'
            elif db_name == 'sic':
                default_id_col = 'CaseID'  # SICdb uses CaseID (uppercase)
            elif db_name == 'mimic':
                default_id_col = 'icustay_id'  # MIMIC-III uses icustay_id
            # 也可以从 id_configs 获取
            if hasattr(data_source.config, 'id_configs') and 'icustay' in data_source.config.id_configs:
                default_id_col = data_source.config.id_configs['icustay'].id
        
        # 将ICUTable/WinTbl/IdTbl转换为DataFrame字典
        # 🔧 FIX 2026-03-10: WinTbl inherits from IdTbl (not ICUTable), so isinstance(table, ICUTable)
        # fails for WinTbl/TsTbl/IdTbl. Use hasattr(table, 'data') as a generic check.
        # 🚀 优化：不再 .copy()。merge_concepts_r_style 的 rename/drop_duplicates 
        # 都会创建新对象，不会修改原始 DataFrame。缓存在顶层 finally 中清空。
        concept_data: Dict[str, pd.DataFrame] = {}
        # Preserve producer-owned time metadata while unwrapping ICUTable /
        # TsTbl objects.  Falling back only to a hand-maintained list of column
        # names made valid event concepts look static whenever a source used a
        # less common index name (for example eICU ``drugoffset`` for
        # phenytoin, AUMC ``registeredat`` for sampling, or MIMIC
        # ``chartdate``).  Those concepts then created a synthetic null-time
        # row during the outer merge.  The table metadata is the authoritative
        # time binding and must travel with the frame until names are aligned.
        declared_time_columns: Dict[str, str] = {}
        declared_duration_columns: Dict[str, str] = {}
        for name, table in tables.items():
            if isinstance(table, ICUTable):
                df = table.data
                if table.index_column and table.index_column in df.columns:
                    declared_time_columns[name] = table.index_column
                # 重命名值列为概念名
                if name not in df.columns:
                    # 查找可能的值列 - 优先使用 ICUTable 元数据中的 value_column
                    value_candidates = []
                    if table.value_column and table.value_column in df.columns:
                        value_candidates.append(table.value_column)
                    value_candidates.extend(['value', 'valuenum'])
                    for cand in value_candidates:
                        if cand in df.columns and cand != name:
                            df = df.rename(columns={cand: name})
                            break
                concept_data[name] = df
            elif hasattr(table, 'data') and isinstance(table.data, pd.DataFrame):
                # Handle WinTbl/TsTbl/IdTbl which have .data but don't inherit from ICUTable
                df = table.data
                declared_index = getattr(table, 'index_column', None) or getattr(table, 'index_var', None)
                if declared_index and declared_index in df.columns:
                    declared_time_columns[name] = declared_index
                # A declared elapsed duration shares the aligned index clock;
                # redundant source endpoints may still be absolute timestamps.
                declared_duration = getattr(table, 'dur_var', None)
                if (
                    name == "mech_vent"
                    and db_name in {"mimic", "mimic_demo"}
                    and declared_duration
                    and declared_duration in df.columns
                ):
                    declared_duration_columns[name] = declared_duration
                elif compat.merged_window_duration_column(name, df, declared_duration):
                    declared_duration_columns[name] = declared_duration
                if name not in df.columns:
                    # For WinTbl, try index_var as value column candidate
                    value_candidates = ['value', 'valuenum']
                    if hasattr(table, 'index_var') and table.index_var:
                        value_candidates.append(table.index_var)
                    for cand in value_candidates:
                        if cand in df.columns and cand != name:
                            df = df.rename(columns={cand: name})
                            break
                concept_data[name] = df
            elif isinstance(table, pd.DataFrame):
                df = table
                if name not in df.columns:
                    for cand in ['value', 'valuenum']:
                        if cand in df.columns and cand != name:
                            df = df.rename(columns={cand: name})
                            break
                concept_data[name] = df
        
        if not concept_data:
            return pd.DataFrame(columns=list(concept_names))

        # Empty producers still own their value type. Save it before the
        # consuming merge releases frames and omits their empty columns.
        value_dtypes = {
            name: frame[name].dtype
            for name, frame in concept_data.items() if name in frame.columns
        }
        if consume_sources:
            # All source reads and recursive callbacks have completed before
            # this merge starts.  Retaining resolver/data-source caches and
            # the ICUTable mapping until after the final wide concat kept
            # several aliases to every large concept frame alive at the exact
            # eICU respiratory peak.  ``concept_data`` now owns the frames
            # required below, so the other references can be released safely.
            with self._cache_lock:
                self._concept_cache.clear()
                self._concept_data_cache.clear()
                self._clear_raw_concept_cache()
                self._table_cache.clear()
                self._drop_cache_accounting()
            if data_source is not None:
                data_source.clear_cache()
            if isinstance(tables, MutableMapping):
                tables.clear()
        
        # 检测ID列和时间列
        id_col = None
        time_col = None
        _time_candidates = ['charttime', 'datetime', 'givenat', 'time', 'starttime', 'start', 'index_var',
                     'measuredat_minutes', 'measuredat',  # AUMC: measuredat_minutes first!
                     'Offset', 'offset',  # SICdb: Offset (uppercase)
                     'nursingchartoffset', 'labresultoffset', 'observationoffset',
                     'respchartoffset', 'intakeoutputoffset', 'infusionoffset']
        for declared_time in declared_time_columns.values():
            if declared_time not in _time_candidates:
                _time_candidates.append(declared_time)
        for df in concept_data.values():
            if df is None or df.empty:
                continue
            id_candidates = [default_id_col, 'CaseID', 'caseid', 'icustay_id', 'stay_id', 'subject_id', 'patientunitstayid', 'admissionid', 'patientid']
            for cand in id_candidates:
                if cand in df.columns:
                    id_col = cand
                    break
            for cand in _time_candidates:
                if cand in df.columns:
                    time_col = cand
                    break
            if id_col and time_col:
                break
        
        if not id_col:
            id_col = default_id_col
        if not time_col:
            time_col = 'charttime'
        
        # 🔧 FIX: 标准化每个概念 DataFrame 的时间列名
        # DuckDB path 输出 'charttime'，raw path 输出原始列名（如 SIC 的 'Offset'）
        # 如果不统一，merge 时会因时间列名不同而丢失数据
        for name in list(concept_data.keys()):
            df = concept_data[name]
            if df is None or df.empty:
                continue
            # Declared elapsed hours take precedence over auxiliary source ends.
            declared_duration = declared_duration_columns.get(name)
            if declared_duration and declared_duration in df.columns:
                if declared_duration != "duration":
                    df = df.drop(columns=["duration"], errors="ignore").rename(
                        columns={declared_duration: "duration"}
                    )
                redundant_end_columns = [
                    column
                    for column in compat.INTERVAL_END_COLUMNS
                    if column in df.columns
                    and column != declared_time_columns.get(name)
                ]
                if redundant_end_columns:
                    df = df.drop(columns=redundant_end_columns)
                concept_data[name] = df
            # The table's declared index is authoritative.  Multi-source
            # concepts can retain an auxiliary column whose name happens to
            # equal the time key selected from an earlier concept.  For
            # example, eICU ``rrt`` declares ``charttime`` after coalescing
            # treatment/intake-output sources but can also retain a boolean
            # ``intakeoutputoffset`` helper column.  Treating that helper as
            # the merge time collapses every RRT event to hour zero.
            declared_time = declared_time_columns.get(name)
            if (
                declared_time
                and declared_time != time_col
                and declared_time in df.columns
            ):
                if time_col in df.columns:
                    df = df.drop(columns=[time_col])
                concept_data[name] = df.rename(
                    columns={declared_time: time_col}
                )
                continue
            if time_col in df.columns:
                continue
            candidates = [
                declared_time_columns.get(name),
                *_time_candidates,
            ]
            for cand in candidates:
                if not cand:
                    continue
                if cand in df.columns:
                    concept_data[name] = df.rename(columns={cand: time_col})
                    break
        
        # 使用compat模块进行合并
        result = compat.merge_concepts_r_style(
            concept_data,
            id_col=id_col,
            time_col=time_col,
            interval_hours=interval_hours,
            consume_input=consume_sources,
            dense_status_columns={
                name for name in concept_data if data_source is not None
                and (definition := self.dictionary.get(name)) is not None
                and any(_is_nullable_status_source(name, src)
                        for src in definition.for_data_source(data_source.config))
            },
            logical_columns=self._declared_logical_names(concept_data, data_source),
        )
        result = self._ensure_requested_concept_columns(
            result,
            concept_names,
            materialize_missing=materialize_missing_concepts,
            value_dtypes=value_dtypes,
            logical_names=self._declared_logical_names(concept_names, data_source),
        )
        
        # 确保概念列按请求的顺序排列
        final_cols = [id_col, time_col]
        for name in concept_names:
            if name in result.columns:
                final_cols.append(name)
        
        # 添加任何其他值列（可能是子组件）
        for col in result.columns:
            if col not in final_cols:
                final_cols.append(col)
        
        final_cols = [c for c in final_cols if c in result.columns]
        result = result[final_cols]
        
        # 统一时间列名为 'charttime' 以保持所有数据库输出一致性
        if time_col != 'charttime' and time_col in result.columns:
            result = result.rename(columns={time_col: 'charttime'})
        
        
        return result


# --------------------------------------------------------------------------
# Dictionary-loading shims (extracted to concept_loader.py 2026-05-17,
# Phase 1). Re-exported so ``from easyicu.concept import load_dictionary``
# etc. keeps working. The lru_cache on _load_concept_dict_cached lives in
# concept_loader; do not re-decorate here.
# --------------------------------------------------------------------------
from .loader import (  # noqa: F401
    _get_concept_bounds,
    _load_concept_dict_cached,
    load_concept_dict_cached,
)


# --------------------------------------------------------------------------
# Source-level callback dispatcher (extracted to concept_callback_apply.py
# 2026-05-17, Phase 2). Re-exported so existing callers — notably
# ``easyicu.base`` — keep working unchanged.
# --------------------------------------------------------------------------
from .callback_apply import _apply_callback, apply_callback  # noqa: F401


# --------------------------------------------------------------------------
# R-style callback expression parsers (extracted to concept_expr_parser.py
# 2026-05-17, Phase 1). Re-exported below so callers can keep using the
# underscore names.
# --------------------------------------------------------------------------
from .expr_parser import (  # noqa: F401, E402
    _apply_binary_op,
    _default_aggregator_for_dtype,
    _maybe_float,
    _maybe_int,
    _maybe_timedelta,
    _parse_binary_op,
    _parse_literal,
    _parse_mapping,
    _parse_r_arguments,
    _parse_r_value,
    _split_arguments,
    _strip_quotes,
)

# --------------------------------------------------------------------------
# Public dictionary loader (extracted to concept_loader.py 2026-05-17,
# Phase 1). The ``Concept`` alias now lives in concept_schema and is
# re-exported in the schema import block near the top of this file.
# --------------------------------------------------------------------------
from .loader import load_dictionary  # noqa: F401, E402
