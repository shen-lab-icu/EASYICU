"""Data loading utilities for ICU datasets."""

from __future__ import annotations

from easyicu.runtime import duckdb_spill
from . import storage_layout
from .storage_seal_publication import (
    assert_roots_published,
    assert_source_published,
    configured_publication_roots,
)
import enum
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
import logging
import re
import uuid
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple
from threading import RLock

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .utils.icu_window import IcuEpisodeWindow


class MissingTableSourceError(KeyError):
    """The source has no file or registration for this table (absence).

    A ``KeyError`` subclass, so existing callers keep their behaviour; an
    optional-channel reader can tell absence from a column or schema fault.
    """


class SourceTimeFormatError(storage_layout.StorageIntegrityError):
    """A declared relative-offset time column mixes numeric and other tokens.

    Which reading applies cannot be decided from the values: the column would
    become numbers or calendar datetimes depending on which rows a batch holds.
    Not a ``ValueError``, so readers cannot mistake it for an absent source.
    """

    def __init__(self, table: str, column: str, *, numeric: int, other: int):
        self.reason = "mixed_time_tokens"
        self.table = table
        self.column = column
        super().__init__(
            f"mixed_time_tokens: {table}.{column} holds {numeric} numeric and "
            f"{other} non-numeric non-blank values; the source declares relative "
            "offsets, so this column cannot be read as either"
        )


def _epoch_hours_floor_sql(epoch_seconds: str, interval_hours: float) -> str:
    """SQL: floor an elapsed-seconds expression to the grid, in ICU hours.

    Hourly grids keep the established ``FLOOR(s / 3600.0 / h) * h``. A sub-hour
    grid (the minute opt-in) floors exact seconds instead: ``s / 3600 / (1/60)``
    can land just below an integer for a sample exactly on a minute boundary
    (k = 31, 62, 123, ...) and move it into the previous minute (S853c).
    """
    if interval_hours >= 1.0:
        return f"FLOOR({epoch_seconds} / 3600.0 / {interval_hours}) * {interval_hours}"
    return f"FLOOR({epoch_seconds} / {round(interval_hours * 3600.0, 6)!r}) * {interval_hours}"


def _consumed_clock_table(data_source: Any, table: str, path) -> Path:
    """Record a clock/identity table a DuckDB query opens by name as consumed.

    These relations (AUMC ``admissions``, SICdb ``cases``, HiRID ``general``,
    MIMIC ``icustays``, community ``stays``) are joined in SQL beside the
    resolved event files. The file actually read is bound and logged through
    the one consumed-files source (``storage_layout.record_consumed``).
    """
    path = Path(path)
    if path.is_file():
        fmt = (
            storage_layout.FORMAT_CSV
            if path.name.lower().endswith((".csv", ".csv.gz"))
            else storage_layout.FORMAT_PARQUET
        )
        storage_layout.record_consumed(data_source, table, (path,), fmt)
    return path


def _duckdb_path(p) -> str:
    """Convert a Path or string to a DuckDB-safe path string.

    On Windows, Path.__str__() produces backslash separators (e.g. ``D:\\data\\file.parquet``).
    DuckDB's ``read_parquet()`` and glob functions expect forward slashes on all platforms.
    This helper normalises the path to forward slashes so DuckDB SQL works cross-platform.
    """
    return str(p).replace('\\', '/')


def _duckdb_identifier(value: object) -> str:
    """Quote an internal DuckDB identifier, including translated source labels."""

    return '"' + str(value).replace('"', '""') + '"'


def _duckdb_sql_literal(value: Any) -> str:
    """Return one safely quoted scalar for an internal DuckDB predicate."""

    if value is None:
        return "NULL"
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if bool(value) else "FALSE"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError("non-finite values cannot be used in DuckDB filters")
        return repr(numeric)
    return "'" + str(value).replace("'", "''") + "'"


def _aumc_admissions_relation_sql(data_source: Any) -> str:
    """Return a DuckDB relation for AUMC's ICU admission clock origin.

    AUMC event timestamps are measured on a database-wide millisecond clock.
    Hourly aggregation therefore needs ``admittedat`` before it can choose a
    bucket.  Prefer the configured/resolved table when available, while also
    supporting the CSV-only layout distributed by AmsterdamUMCdb.
    """
    base_path = Path(data_source.base_path)
    candidates: List[Path] = []

    try:
        resolved = data_source.resolve_loader_from_disk("admissions")
    except (AttributeError, KeyError, TypeError, ValueError):
        resolved = None
    if isinstance(resolved, (str, Path)):
        candidates.append(Path(resolved))

    candidates.extend(
        [
            base_path / "admissions.parquet",
            base_path / "admissions.csv",
            base_path / "admissions.csv.gz",
        ]
    )

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if not candidate.is_file():
            continue
        sql_path = _duckdb_path(candidate).replace("'", "''")
        if candidate.suffix.lower() in {".parquet", ".pq"}:
            _consumed_clock_table(data_source, "admissions", candidate)
            return f"read_parquet('{sql_path}')"
        if candidate.name.lower().endswith((".csv", ".csv.gz")):
            _consumed_clock_table(data_source, "admissions", candidate)
            return f"read_csv_auto('{sql_path}', header=true)"

    raise FileNotFoundError(
        "AUMC relative-time aggregation requires admissions.parquet, "
        "admissions.csv, or admissions.csv.gz under the data source path"
    )


def _sic_cases_relation_sql(data_source: Any) -> str:
    """Return the SICdb cases relation containing the ICU clock origin.

    SICdb event ``Offset`` values are seconds from the primary PDMS/hospital
    admission, while ``cases.ICUOffset`` is the actual ICU-admission offset.
    Official SICdb documentation therefore requires ``Offset - ICUOffset``
    before conversion to ICU-relative hours.
    """

    base_path = Path(data_source.base_path)
    candidates: List[Path] = []
    try:
        resolved = data_source.resolve_loader_from_disk("cases")
    except (AttributeError, KeyError, TypeError, ValueError):
        resolved = None
    if isinstance(resolved, (str, Path)):
        candidates.append(Path(resolved))
    candidates.extend(
        [
            base_path / "cases.parquet",
            base_path / "cases.csv",
            base_path / "cases.csv.gz",
        ]
    )

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if not candidate.is_file():
            continue
        sql_path = _duckdb_path(candidate).replace("'", "''")
        if candidate.suffix.lower() in {".parquet", ".pq"}:
            _consumed_clock_table(data_source, "cases", candidate)
            return f"read_parquet('{sql_path}')"
        if candidate.name.lower().endswith((".csv", ".csv.gz")):
            _consumed_clock_table(data_source, "cases", candidate)
            return f"read_csv_auto('{sql_path}', header=true)"

    raise FileNotFoundError(
        "SICdb ICU-relative aggregation requires cases.parquet, cases.csv, "
        "or cases.csv.gz under the data source path"
    )


def _is_valid_parquet_name(name: str) -> bool:
    """Whether a filename should be treated as a real parquet file.

    Filters macOS AppleDouble sidecars (._foo.parquet) and other hidden dotfiles
    that may be auto-created on NTFS/exFAT/FUSE mounts. DuckDB's read_parquet
    glob would otherwise pick them up and crash with 'No magic bytes found'.
    """
    return name.endswith('.parquet') and not name.startswith('.')


def _enumerate_bucket_parquet_files(directory) -> List[str]:
    """Enumerate only validated bucket installations or ordinary flat files."""
    return storage_layout.enumerate_parquet_files(Path(directory))



def _duckdb_read_parquet_clause(directory, *, union_by_name: bool = True,
                                 hive_partitioning: Optional[bool] = None) -> str:
    """Build the validated logical Parquet relation, hiding physical fields."""
    files = _enumerate_bucket_parquet_files(directory)
    return storage_layout.parquet_relation(tuple(Path(p) for p in files))


def _coerce_string_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas StringDtype columns to object dtype for pandas 3.0 compatibility.

    In pandas 3.0, reading parquet/arrow data returns string columns as pd.StringDtype
    (backed by pyarrow) instead of numpy object. This causes TypeError when assigning
    float values using .loc[mask, col], which is common in EasyICU callbacks.

    This function converts StringDtype columns back to numpy object dtype so that
    existing code works correctly without modification.
    """
    if df.empty:
        return df
    str_cols = [c for c in df.columns if isinstance(df[c].dtype, pd.StringDtype)]
    if str_cols:
        df = df.copy()
        for col in str_cols:
            df[col] = df[col].astype(object)
    return df


def _arrow_to_pandas_compat(arrow_table, **kwargs) -> pd.DataFrame:
    """Convert Arrow table to pandas DataFrame with StringDtype→object coercion.

    Wraps arrow_table.to_pandas() to ensure string columns use numpy object dtype
    rather than pd.StringDtype, preventing pandas 3.0 compatibility issues.
    Also downcasts float64 to float32 for memory savings (~50% reduction).
    """
    try:
        import pyarrow as pa
        # Map all string/large_string types to numpy object to avoid pd.StringDtype
        # Map float64 → float32 for memory savings (safe for medical values)
        def types_mapper(arrow_type):
            if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
                return np.dtype('O')
            #if pa.types.is_float64(arrow_type):
            #    return np.dtype('float32')
            return None
        df = arrow_table.to_pandas(types_mapper=types_mapper, **kwargs)
    except Exception:
        df = arrow_table.to_pandas(**kwargs)
        df = _coerce_string_dtypes(df)
    return df

from .value_failures import TYPED_VALUE_FAILURES
from .config import DataSourceConfig, DataSourceRegistry, DatasetOptions
from .table import ICUTable

# 全局调试开关 - 设置为 False 可以减少输出
DEBUG_MODE = False
logger = logging.getLogger(__name__)


class DuckDBQueryInterrupted(RuntimeError):
    """Typed boundary for a user-requested interruption of a DuckDB query."""


def _raise_if_duckdb_interrupted(error: BaseException) -> None:
    """Translate only DuckDB's explicit interrupt signal; preserve real IO errors."""

    import duckdb

    interrupt_error = getattr(duckdb, "InterruptException", None)
    if interrupt_error is not None and isinstance(error, interrupt_error):
        raise DuckDBQueryInterrupted(str(error)) from error

# 🚀 DuckDB 连接复用：每个线程维护一个 in-memory 连接，避免反复创建/销毁
import threading as _threading
_duckdb_local = _threading.local()


def _default_duckdb_threads() -> int:
    """Bound one DuckDB connection by the effective-memory worker policy."""

    import os

    raw = os.environ.get("EASYICU_DUCKDB_THREADS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            logger.warning("Ignoring invalid EASYICU_DUCKDB_THREADS=%r", raw)
    try:
        from easyicu.runtime.parallel_config import get_global_config

        return max(1, min(8, int(get_global_config().max_workers)))
    except Exception:
        return 1


def _default_duckdb_memory_limit_gb() -> float:
    """Size DuckDB buffers from process-effective, not host, free memory."""

    try:
        from easyicu.runtime.memory_manager import get_effective_memory_info

        available_gb = (
            get_effective_memory_info().effective_available_mb / 1024.0
        )
        return max(1.0, min(available_gb * 0.15, 4.0))
    except Exception:
        return 1.0

def _get_duckdb_connection():
    """获取当前线程的 DuckDB 连接（复用已有连接）"""
    import duckdb
    con = getattr(_duckdb_local, 'con', None)
    if con is None:
        con = duckdb_spill.connect()
        con.execute("SET timezone='UTC'")
        con.execute("SET enable_progress_bar = false")
        con.execute("SET enable_progress_bar_print = false")
        # 🚀 性能优化: 支持通过环境变量限制 DuckDB 线程数
        # 并行模式下 6 个进程 × 默认线程数(half cores) → 严重过度订阅
        import os
        con.execute(f"SET threads = {_default_duckdb_threads()}")
        # 🚀 限制 DuckDB 内存使用，防止在大内存服务器上分配过多缓冲区
        # 默认值为系统内存的 75%（1.5TB 服务器上约 1.1TB），严重浪费
        # 使用保守自适应: min(effective available * 0.15, 4GB),
        # 下限 1GB。配合患者分批和 spill，避免 8GB 工作站上
        # DuckDB 缓冲区与 Pandas/Arrow 嵌套工作集争抢内存。
        _mem_limit = os.environ.get('EASYICU_DUCKDB_MEMORY_LIMIT')
        if _mem_limit:
            con.execute(f"SET memory_limit = '{_mem_limit}'")
        else:
            _duck_gb = _default_duckdb_memory_limit_gb()
            con.execute(f"SET memory_limit = '{_duck_gb:.1f}GB'")
        _duckdb_local.con = con
    return con


def get_duckdb_interrupt_callback() -> Callable[[], None]:
    """Return the interrupt hook for this worker thread's reused connection."""

    return _get_duckdb_connection().interrupt

def _close_duckdb_connections():
    """关闭所有缓存的 DuckDB 连接"""
    con = getattr(_duckdb_local, 'con', None)
    if con is not None:
        try:
            con.close()
        except Exception:
            pass
        _duckdb_local.con = None

# 🚀 大表预过滤：只加载概念字典声明过的 itemids/variableids。
# 原始表很大，过滤后性能提升明显。白名单必须跟随 concept-dict.json /
# sofa2-dict.json 自动变化，避免字典新增 id 后被底层大表预过滤丢掉。
#
# Degraded-fallback counter (A-P2-13): incremented each time the bucket
# manifest fast path is unreadable/stale and enumeration falls back to a live
# scan. Kept as a plain module counter + LOGGER.warning at the fallback site
# so manifest rot stays observable without changing the fallback behaviour.
_BUCKET_MANIFEST_DEGRADED_COUNT: int = 0
AUMC_NUMERICITEMS_EXTRA_ITEMIDS: set[int] = set()
MIIV_CHARTEVENTS_EXTRA_ITEMIDS: set[int] = set()
MIIV_LABEVENTS_EXTRA_ITEMIDS: set[int] = set()
MIMIC_DEMO_CHARTEVENTS_EXTRA_ITEMIDS: set[int] = set()
MIMIC_DEMO_LABEVENTS_EXTRA_ITEMIDS: set[int] = set()
HIRID_OBSERVATIONS_EXTRA_VARIABLEIDS: set[int] = set()


def _source_ids(source_def: Mapping[str, Any]) -> set[int]:
    ids = source_def.get("ids")
    if isinstance(ids, int):
        return {ids}
    if isinstance(ids, list):
        return {item for item in ids if isinstance(item, int)}
    return set()


def _dictionary_source_ids(dataset: str, table: str, sub_var: str) -> set[int]:
    import json
    from importlib import resources

    source_ids: set[int] = set()
    data_package = "easyicu.data"
    for filename in ("concept-dict.json", "sofa2-dict.json"):
        resource = resources.files(data_package).joinpath(filename)
        payload = json.loads(resource.read_text(encoding="utf8"))
        if not isinstance(payload, Mapping):
            continue
        for concept_def in payload.values():
            if not isinstance(concept_def, Mapping):
                continue
            sources = concept_def.get("sources")
            if not isinstance(sources, Mapping):
                continue
            dataset_sources = sources.get(dataset, [])
            if not isinstance(dataset_sources, list):
                continue
            for source_def in dataset_sources:
                if not isinstance(source_def, Mapping):
                    continue
                if (
                    source_def.get("table") == table
                    and source_def.get("sub_var") == sub_var
                ):
                    source_ids.update(_source_ids(source_def))
    return source_ids


AUMC_NUMERICITEMS_ITEMIDS = (
    _dictionary_source_ids("aumc", "numericitems", "itemid")
    | AUMC_NUMERICITEMS_EXTRA_ITEMIDS
)
MIIV_CHARTEVENTS_ITEMIDS = (
    _dictionary_source_ids("miiv", "chartevents", "itemid")
    | MIIV_CHARTEVENTS_EXTRA_ITEMIDS
)
MIIV_LABEVENTS_ITEMIDS = (
    _dictionary_source_ids("miiv", "labevents", "itemid")
    | MIIV_LABEVENTS_EXTRA_ITEMIDS
)
MIMIC_DEMO_CHARTEVENTS_ITEMIDS = (
    _dictionary_source_ids("mimic_demo", "chartevents", "itemid")
    | MIMIC_DEMO_CHARTEVENTS_EXTRA_ITEMIDS
)
MIMIC_DEMO_LABEVENTS_ITEMIDS = (
    _dictionary_source_ids("mimic_demo", "labevents", "itemid")
    | MIMIC_DEMO_LABEVENTS_EXTRA_ITEMIDS
)

# eICU nursecharting has multiple semantic columns in the dictionary
# (nursingchartcelltypevalname, nursingchartcelltypevallabel, nursingchartvalue).
# Keep this only as a concept-specific exact-filter helper; do not apply it as a
# global table filter, because a single-column whitelist drops label/value regex
# sources such as CVP, ECMO, sedation, and delirium.
EICU_NURSECHARTING_IDS = {
    # GCS 相关
    'GCS Total', 'Eyes', 'Sedation Score', 'Motor', 'Verbal',
    # 谵妄相关 (SOFA-2 delirium_positive) - 使用 nursingchartcelltypevalname 的值
    'Value', 'Delirium Score', 'Delirium Scale',
    # ECMO 相关 (通过 O2 Admin Device 记录)
    'O2 Admin Device',
}

# 🚀 VALUE-TO-ITEMID 映射表：用于优化 sub_var: value 类型的概念加载
# 当概念定义使用 sub_var: value 时，需要扫描全表来匹配 value
# 但如果我们知道哪些 itemid 包含目标 value，就可以使用 bucket 优化
# 结构: {db_name: {table_name: {value_col: {value: [itemids]}}}}
# 例如: ett_gcs (miiv) 使用 value='No Response-ETT'，对应 itemid=223900
VALUE_TO_ITEMID_MAPPING = {
    'miiv': {
        'chartevents': {
            'value': {
                # ett_gcs: 用于识别气管插管状态
                # value='No Response-ETT' 只出现在 itemid=223900 (GCS - Verbal Response)
                'No Response-ETT': {223900},
                '1.0 ET/Trach': {223900},  # 同样是插管状态
            }
        }
    },
    'mimic': {
        'chartevents': {
            'value': {
                'No Response-ETT': {223900, 723},
                '1.0 ET/Trach': {223900, 723},
            }
        }
    },
}
# The MIMIC-III demo is a subset of the same CareVue/MetaVision schema: it reads
# the full mapping, including CareVue verbal item 723 (ett_gcs on the demo).
VALUE_TO_ITEMID_MAPPING['mimic_demo'] = VALUE_TO_ITEMID_MAPPING['mimic']

HIRID_OBSERVATIONS_VARIABLEIDS = (
    _dictionary_source_ids("hirid", "observations", "variableid")
    | HIRID_OBSERVATIONS_EXTRA_VARIABLEIDS
)

# 🚀 性能优化：最小必要列集（自动应用）
MINIMAL_COLUMNS = {
    'chartevents': ['stay_id', 'charttime', 'itemid', 'valuenum', 'valueuom', 'value'],
    'labevents': ['subject_id', 'hadm_id', 'charttime', 'itemid', 'valuenum', 'valueuom'],
    'outputevents': ['stay_id', 'charttime', 'itemid', 'value'],
    'procedureevents': ['stay_id', 'starttime', 'endtime', 'itemid', 'value'],  # 添加endtime列用于WinTbl
    'datetimeevents': ['stay_id', 'charttime', 'itemid', 'value'],
    'inputevents': ['stay_id', 'starttime', 'endtime', 'itemid', 'amount', 'amountuom'],
    'icustays': ['stay_id', 'subject_id', 'hadm_id', 'intime', 'outtime', 'los'],
    'd_items': ['itemid', 'label', 'category'],
}

class FilterOp(str, enum.Enum):
    """Supported filter operations for table loading."""

    EQ = "=="
    IN = "in"
    BETWEEN = "between"
    REGEX = "regex"

@dataclass
class FilterSpec:
    """Declarative filter specification for table loading."""

    column: str
    op: FilterOp
    value: Any
    metadata: Optional[Dict[str, Any]] = field(default=None)  # ✅ 存储额外信息，如原始 stay_id
    _value_set: Optional[set] = field(default=None, init=False, repr=False)  # ⚡ 缓存set版本的value

    def __post_init__(self):
        """⚡ 性能优化: 预计算value的set形式用于isin操作"""
        if self.op == FilterOp.IN:
            if isinstance(self.value, str):
                self._value_set = {self.value}
            elif hasattr(self.value, '__iter__'):
                self._value_set = set(self.value)
            else:
                self._value_set = {self.value}

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        # ⚡ 性能优化: 返回视图而非副本，由调用者决定是否需要copy
        if self.op == FilterOp.EQ:
            mask = frame[self.column] == self.value
            return frame.loc[mask]
        if self.op == FilterOp.IN:
            # ⚡ 使用预计算的set，避免每次都list转换
            mask = frame[self.column].isin(self._value_set)
            return frame.loc[mask]
        if self.op == FilterOp.BETWEEN:
            lower, upper = self.value
            mask = frame[self.column].between(lower, upper)
            return frame.loc[mask]
        if self.op == FilterOp.REGEX:
            # Regex filtering for rgx_itm concepts (e.g., drug names)
            mask = frame[self.column].str.contains(self.value, case=False, na=False, regex=True)
            return frame.loc[mask]
        raise ValueError(f"Unsupported filter operation: {self.op}")

def _narrow_to_stays(data_source, table_name, selector_column, selector_values, target_files, stay_column, stay_values):
    """Re-resolve a loader's file set with its own direct stay predicate.

    Only a variable × stay layout narrows; any other layout returns the same
    files. Returns ``(files, glob_pattern, relation)`` for the loader to use.
    """
    if stay_values:
        narrowed = data_source.resolve_target_files(
            table_name, selector_column, selector_values,
            stay_column=stay_column, stay_values=stay_values,
        )
        if narrowed:
            target_files = narrowed
    glob_pattern = "[" + ", ".join(_duckdb_sql_literal(_duckdb_path(f)) for f in target_files) + "]"
    return target_files, glob_pattern, storage_layout.parquet_relation(target_files)


def _direct_stay_predicate(patient_ids_filter) -> Tuple[Optional[str], Optional[list]]:
    """The (column, values) of a direct ``column IN values`` / ``= value`` filter."""
    if patient_ids_filter is None or patient_ids_filter.op not in (FilterOp.IN, FilterOp.EQ):
        return None, None
    values = patient_ids_filter.value
    if values is None:
        return None, None
    if isinstance(values, pd.Series):
        values = values.tolist()
    elif isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        values = [values]
    return str(patient_ids_filter.column), list(values)


class ICUDataSource:
    """Lightweight facade that loads tables for a concrete dataset instance."""

    # 全局格式优先级配置
    _global_format_priority: Optional[List[str]] = None

    @classmethod
    def set_format_priority(cls, priority: List[str]) -> None:
        """设置全局文件格式优先级
        
        Args:
            priority: 格式列表（当前只支持 ['parquet']）
        
        Examples:
            >>> # 只使用 Parquet 格式（纯 Python，无需 R）
            >>> ICUDataSource.set_format_priority(['parquet'])
        """
        cls._global_format_priority = priority

    @classmethod
    def get_format_priority(cls) -> List[str]:
        """获取当前的格式优先级配置
        
        Returns:
            格式列表，按优先级排序
        """
        # 1. 如果设置了全局优先级，使用全局配置
        if cls._global_format_priority is not None:
            return cls._global_format_priority
        
        # 2. 检查环境变量
        import os
        env_priority = os.environ.get('EASYICU_FORMAT_PRIORITY')
        if env_priority:
            return [fmt.strip() for fmt in env_priority.split(',')]
        
        # 只支持 Parquet 格式
        return ['parquet']

    def __init__(
        self,
        config: DataSourceConfig,
        *,
        base_path: str | Path | None = None,
        table_sources: Optional[Mapping[str, Any]] = None,
        registry: Optional[DataSourceRegistry] = None,
        default_format: str = "parquet",
        enable_cache: bool = True,
        format_priority: Optional[List[str]] = None,
        publication_excluded_paths: Sequence[str | Path] = (),
    ) -> None:
        """初始化数据源
        
        Args:
            config: 数据源配置
            base_path: 数据文件基础路径
            table_sources: 表数据源映射（可选）
            registry: 数据源注册表（可选）
            default_format: 默认格式（已废弃，使用 format_priority）
            enable_cache: 是否启用缓存
            format_priority: 文件格式优先级（可选），例如 ['parquet', 'fst', 'csv']
                           如果未指定，使用全局配置或环境变量
        """
        self.config = config
        self.base_path = Path(base_path) if base_path else None
        self._table_sources: MutableMapping[str, Any] = dict(table_sources or {})
        self._publication_excluded_paths = tuple(publication_excluded_paths)
        self.seal_publication_closure = assert_roots_published(
            configured_publication_roots(config, self.base_path, self._table_sources),
            excluded_paths=self._publication_excluded_paths,
        ).to_dict()
        self.default_format = default_format
        self.registry = registry
        self._dataset_sources: Dict[str, DatasetOptions] = {
            name: table.dataset
            for name, table in self.config.tables.items()
            if table.dataset is not None
        }
        self.enable_cache = enable_cache
        self._table_cache: dict = {}  # 缓存已加载的原始表数据
        self._table_cache_sources: dict = {}  # cache_key -> (identity, captured reads) of the payload
        self._preloaded_tables: dict = {}  # 🚀 预加载的完整表（用于多患者批处理）
        self._bucket_dir_logged: set = set()  # 🔧 已打印日志的分桶目录（避免重复日志）
        self._bucket_dir_cache: dict = {}  # 缓存已发现的分桶目录（只缓存正结果）
        self._flat_parquet_dir_cache: dict = {}  # 缓存已发现的扁平 parquet 目录（只缓存正结果）
        self._bucket_hash_cache: dict = {}  # 缓存 itemid 集合 -> bucket 集合
        self._bucket_hash_item_cache: dict = {}  # 缓存单个 itemid -> bucket
        self._bucket_layout_cache: dict = {}  # 缓存 bucket_id 目录与 parquet 文件列表
        self._parquet_columns_cache: dict = {}  # 缓存 parquet 文件集合的 schema 列名
        self._parquet_file_columns_cache: dict = {}  # 缓存单个 parquet 文件 schema 列名
        self.format_priority = format_priority or self.get_format_priority()
        self._lock = RLock()

    def register_table_source(self, table: str, source: Any) -> None:
        """Register a callable/file path used to load ``table``."""
        self.seal_publication_closure = assert_roots_published(
            configured_publication_roots(
                self.config, self.base_path, {**self._table_sources, table: source}
            ),
            excluded_paths=self._publication_excluded_paths,
        ).to_dict()
        self._table_sources[table] = source

    def cache_source_identity(self, cache_dir: Path) -> Optional[str]:
        """Bind reusable concept results to current input content and config.

        Callable loaders have no immutable content identity: their results may
        change without their Python identity changing, so disk reuse is disabled.
        """
        import hashlib
        from .content_identity import data_path_fingerprint

        digest = hashlib.sha256(self.config.model_dump_json().encode())
        paths = [self.base_path] if self.base_path is not None else []
        for dataset in self._dataset_sources.values():
            if dataset.path:
                path = Path(dataset.path)
                paths.append(path if path.is_absolute() else (self.base_path or Path.cwd()) / path)
        for name, source in sorted(self._table_sources.items()):
            digest.update(name.encode())
            if isinstance(source, (str, Path)):
                paths.append(Path(source))
            else:
                return None
        if not paths and not self._table_sources:
            return None
        for path in sorted(set(Path(p).resolve() for p in paths)):
            if not path.exists():
                return None
            digest.update(data_path_fingerprint(path, exclude_dir=cache_dir).encode())
        return digest.hexdigest()
    
    def clear_cache(self) -> None:
        """清除表缓存,释放内存。"""
        with self._lock:
            self._table_cache.clear()
            self._table_cache_sources.clear()
            self._preloaded_tables.clear()
            self._bucket_dir_cache.clear()
            self._flat_parquet_dir_cache.clear()
            self._bucket_hash_cache.clear()
            self._bucket_hash_item_cache.clear()
            self._bucket_layout_cache.clear()
            self._parquet_columns_cache.clear()
            self._parquet_file_columns_cache.clear()
    
    def clear(self) -> None:
        """Alias for clear_cache, used by CacheManager."""
        self.clear_cache()
    
    def preload_tables(self, table_names: List[str], patient_ids: Optional[List[int]] = None) -> None:
        """
        🚀 预加载大表到内存，避免重复I/O
        
        Args:
            table_names: 要预加载的表名列表
            patient_ids: 可选的患者ID列表，用于预过滤
        """
        base_patient_ids = list(patient_ids) if patient_ids is not None else None
        for table_name in table_names:
            with self._lock:
                if table_name in self._preloaded_tables:
                    continue
                
            # 加载完整表（使用最小列集）
            columns = MINIMAL_COLUMNS.get(table_name)
            
            # 不使用filters，直接加载完整表
            table = self.load_table(table_name, columns=columns, verbose=False)
            df = table.dataframe()  # 修正：这是个方法
            
            # 如果提供了patient_ids，预过滤
            if base_patient_ids is not None:
                id_col = None
                filter_ids = base_patient_ids
                if 'stay_id' in df.columns:
                    id_col = 'stay_id'
                elif 'subject_id' in df.columns:
                    # 需要从icustays获取subject_id映射
                    if table_name != 'icustays':
                        icustays = self.load_table('icustays', columns=['stay_id', 'subject_id'], verbose=False)
                        icustays_df = icustays.dataframe()
                        subject_ids = icustays_df[icustays_df['stay_id'].isin(base_patient_ids)]['subject_id'].dropna().astype(int).unique()
                        id_col = 'subject_id'
                        filter_ids = subject_ids.tolist()
                
                if id_col and filter_ids is not None:
                    df = df[df[id_col].isin(filter_ids)]
            
            with self._lock:
                self._preloaded_tables[table_name] = df
            logger.info(f"📦 Preloaded table {table_name}: {len(df):,} rows")
    
    def get_preloaded_table(self, table_name: str) -> Optional[pd.DataFrame]:
        """获取预加载的表"""
        with self._lock:
            table = self._preloaded_tables.get(table_name)
        return table
    
    def get_cache_info(self) -> dict:
        """获取缓存信息。"""
        with self._lock:
            total_size = sum(df.memory_usage(deep=True).sum() for df in self._table_cache.values())
            cached_tables = len(self._table_cache)
        return {
            'cached_tables': cached_tables,
            'memory_mb': total_size / (1024 * 1024)
        }

    def load_table(
        self,
        table_name: str,
        *,
        columns: Optional[Iterable[str]] = None,
        filters: Optional[Iterable[FilterSpec]] = None,
        verbose: bool = False,
        _native_urine_clock: bool = False,
    ) -> ICUTable:
        """Load and wrap a table according to the stored configuration."""
        
        table_cfg = self.config.get_table(table_name)
        if self.config.name == 'miiv' and table_name == 'labevents':
            return load_miiv_labs(self, columns, filters)

        # R5-EICU-006: identity requires ALL raw fields, before projection.
        eicu_io = self.config.name in {"eicu", "eicu_demo"} and table_name == "intakeoutput"
        if eicu_io:
            columns = None

        requested_columns: tuple[str, ...] = ()
        # Sparse infusion callbacks need typed fields even when inputevents is absent.
        # eMAR callbacks use a missing status column to detect an unavailable source.
        if (
            self.config.name == "miiv"
            and table_name == "inputevents"
            and columns is not None
        ):
            columns = requested_columns = tuple(columns)

        # ✅ 关键修复：提前保存原始 stay_id 过滤器值
        # 因为后续对于 hospital tables (labevents等) 会将 stay_id 转换成 subject_id/hadm_id
        # 但转换后无法恢复原始 stay_id，导致 join 后引入额外患者
        # 🔧 FIX 2026-02-07: 添加 services 表（用于 adm 概念），只有 hadm_id 无 stay_id
        # 🔧 FIX 2026-02-07: 添加 mimic (MIMIC-III) 支持，使用 icustay_id
        hospital_tables = ['prescriptions', 'labevents', 'microbiologyevents', 'emar', 'pharmacy', 'services']
        original_stay_ids = None
        if table_name in hospital_tables and self.config.name in ['miiv', 'mimic_demo', 'mimic', 'nwicu']:
            if filters:
                for spec in filters:
                    # 🔧 FIX: MIMIC-III 使用 icustay_id
                    id_col_to_check = 'icustay_id' if self.config.name in ('mimic', 'mimic_demo') else 'stay_id'
                    if spec.column == id_col_to_check and spec.op == FilterOp.IN:
                        original_stay_ids = set(spec.value)  # 保存原始目标 stay_ids
                        print(f"💾 [{table_name}] 保存原始 {id_col_to_check} 过滤器: {len(original_stay_ids)} 个患者")
                        break

        # 🚀 优化1：优先使用预加载的表
        preloaded_frame = None
        with self._lock:
            if table_name in self._preloaded_tables:
                preloaded_frame = self._preloaded_tables[table_name]

        if preloaded_frame is not None:
            frame_view = drop_mimic_chart_errors(preloaded_frame, self.config.name, table_name)
            if self.config.name in {'mimic', 'mimic_demo'}:
                frame_view = frame_view.rename(columns=lambda c: c.lower() if isinstance(c, str) else c)
            columns = mimic_source_columns(self.config.name, table_name, columns, frame_view.columns)

            # 应用列过滤（避免提前复制整张表）
            if columns is not None:
                available_cols = [c for c in columns if c in frame_view.columns]
                frame_view = frame_view.loc[ :, available_cols]

            # 应用行过滤
            if filters:
                frame_filtered = frame_view
                for spec in filters:
                    frame_filtered = spec.apply(frame_filtered)
            else:
                frame_filtered = frame_view

            frame = frame_filtered.copy()
        else:
            # 🚀 优化2：列选择策略
            # - 对于宽表（vitalperiodic等）：只加载 ID列 + 时间列 + 传入的 value_var
            # - 对于长表（chartevents等）：使用 MINIMAL_COLUMNS_MAP 预定义列集
            from .load_concepts import MINIMAL_COLUMNS_MAP, USE_MINIMAL_COLUMNS
            
            # 🎯 宽表列表：这些表的值直接存储在列名中（如 heartrate, temperature）
            # 不使用 itemid 过滤，应该只加载概念所需的值列
            WIDE_TABLES = {'vitalperiodic', 'vitalaperiodic'}
            
            # 🚀 宽表预加载优化：第一次加载时预加载所有常用value列
            # 这样后续概念可以直接从缓存取，避免重复读取parquet
            
            # 🚀 宽表优化：识别value列用于NULL过滤
            # 宽表的value列就是传入的columns中除了ID列和时间列以外的列
            wide_table_value_columns = None  # 用于DuckDB WHERE value IS NOT NULL优化
            
            if table_name in WIDE_TABLES and columns is not None:
                # 对于宽表，使用动态列选择：ID列 + 时间列 + 传入的值列
                table_cfg = self.config.get_table(table_name)
                base_cols = set()
                id_and_time_cols = set()  # 记录ID列和时间列
                
                # 添加 ID 列（优先使用表配置，否则使用 icustay 级别的 ID）
                if table_cfg.defaults.id_var:
                    base_cols.add(table_cfg.defaults.id_var)
                    id_and_time_cols.add(table_cfg.defaults.id_var)
                else:
                    # 从数据库 id_cfg 获取 icustay 级别 ID
                    # eICU: patientunitstayid, MIIV: stay_id, AUMC: admissionid
                    icustay_cfg = self.config.id_configs.get('icustay')
                    if icustay_cfg:
                        base_cols.add(icustay_cfg.id)
                        id_and_time_cols.add(icustay_cfg.id)
                    else:
                        # 回退到默认 ID
                        default_id = self.config.get_default_id()
                        if default_id:
                            base_cols.add(default_id)
                            id_and_time_cols.add(default_id)
                    
                # 添加时间列
                if table_cfg.defaults.index_var:
                    base_cols.add(table_cfg.defaults.index_var)
                    id_and_time_cols.add(table_cfg.defaults.index_var)
                    
                # 合并传入的值列（如 heartrate）
                for col in columns:
                    base_cols.add(col)
                
                # 🚀 提取value列（用于NULL过滤）= 传入的columns - ID列 - 时间列
                value_cols = [c for c in columns if c not in id_and_time_cols]
                if value_cols:
                    wide_table_value_columns = value_cols
                    
                columns = list(base_cols)
                if DEBUG_MODE:
                    logger.debug(f"🎯 Wide-table dynamic column selection: {table_name} -> {columns}")
                    logger.debug(f"🎯 Wide-table value columns (for NULL filtering): {wide_table_value_columns}")
                    
            elif USE_MINIMAL_COLUMNS and table_name in MINIMAL_COLUMNS_MAP:
                base_columns = list(MINIMAL_COLUMNS_MAP[table_name])
                
                # 🔧 FIX 2026-01-26: MIMIC-III 使用 icustay_id 而非 stay_id
                # 将 stay_id 替换为 icustay_id（对于 MIMIC-III）
                db_name = self.config.name if hasattr(self, 'config') and hasattr(self.config, 'name') else ''
                if db_name in ('mimic', 'mimic_demo') and 'stay_id' in base_columns:
                    base_columns = [c if c != 'stay_id' else 'icustay_id' for c in base_columns]
                    if DEBUG_MODE:
                        logger.debug("🔄 MIMIC-III column mapping: stay_id -> icustay_id")
                
                if columns is not None:
                    # 合并最小列集和传入的额外列（去重）
                    extra_cols = [c for c in columns if c not in base_columns]
                    columns = base_columns + extra_cols
                    if DEBUG_MODE and extra_cols:
                        logger.debug(f"Expanded minimal column set: {table_name} + {extra_cols} -> {len(columns)} columns")
                else:
                    columns = base_columns
                    if DEBUG_MODE:
                        logger.debug(f"Applying minimal column set optimisation: {table_name} -> {len(columns)} columns")
            else:
                # 对于不在 MINIMAL_COLUMNS_MAP 中的表，加载所有列
                # 这确保 AUMC/HiRID 等数据库的表能正确加载必要的 ID 和值列
                columns = None

            # 提取 patient_ids 过滤器用于分区预过滤
            patient_ids_filter = None
            # 🚀 大表精确 selector 下推：提取除患者 ID 以外的
            # sub_var/ids IN 过滤器，在 DuckDB/PyArrow 读取层就缩小数据。
            # 这不能依赖列名白名单：eICU 的 nursingchartvalue、
            # respchartvaluelabel 等字符串 selector 同样来自已审计的概念字典。
            concept_itemid_filter = None  # (column_name, set_of_ids)
            
            # 🚀 优化：对于缺少 stay_id 的表（如 labevents），如果过滤条件是 stay_id，
            # 需要先查 icustays 转换成 hadm_id 或 subject_id，以便在读取 parquet 时就能过滤
            # 🔧 FIX 2026-02-07: 添加 services 表（用于 adm 概念）
            hospital_tables = ['prescriptions', 'labevents', 'microbiologyevents', 'emar', 'pharmacy', 'services']
            mapped_filter = None
            
            if filters:
                for spec in filters:
                    # 支持各数据库的ID列名
                    id_columns = ['subject_id', 'icustay_id', 'hadm_id', 'stay_id',  # MIMIC
                                 'admissionid', 'patientid',  # AUMC
                                 'patientunitstayid',  # eICU
                                 'patientid',  # HiRID
                                 'CaseID', 'caseid']  # 🔧 FIX 2026-01-26: 添加 SICdb CaseID
                    
                    # 🚀 VALUE-TO-ITEMID 映射优化：处理 sub_var: value 类型的概念
                    # 例如 ett_gcs 使用 value='No Response-ETT'，我们将其转换为 itemid=223900
                    # 这样可以使用 bucket 优化，而不是扫描全表
                    if spec.op == FilterOp.IN and spec.column == 'value':
                        db_name = self.config.name
                        value_mapping = VALUE_TO_ITEMID_MAPPING.get(db_name, {}).get(table_name, {}).get('value', {})
                        if value_mapping:
                            # 收集所有匹配的 itemid
                            mapped_itemids = set()
                            filter_values = spec.value
                            if isinstance(filter_values, str):
                                filter_values = [filter_values]
                            for val in filter_values:
                                if val in value_mapping:
                                    mapped_itemids.update(value_mapping[val])
                            
                            if mapped_itemids:
                                # 使用 itemid 进行 bucket 过滤（快 50x）
                                concept_itemid_filter = ('itemid', mapped_itemids)
                                logger.debug(f"🔄 VALUE-TO-ITEMID mapping: value IN {filter_values} -> itemid IN {mapped_itemids}")
                                # 注意：仍需在内存中应用 value 过滤（因为 itemid 可能包含多种 value）
                                # 这个过滤会在后面的 filters 循环中应用
                                continue

                    # 概念 resolver 在这里只会产生 patient selector 与
                    # source.sub_var selector。患者列在下方单独处理；其他
                    # exact-IN selector 均可以无损前移，不应因新数据库
                    # 使用了新 sub_var 列名而退化为整批载入 Pandas。
                    # ``value`` 的已知 value→itemid 快路径必须先运行；仅当
                    # 没有映射时才直接下推原始 value selector。
                    if spec.op == FilterOp.IN and spec.column not in id_columns:
                        ids = spec.value
                        if isinstance(ids, (list, tuple, set, frozenset)):
                            ids = set(ids)
                        elif not isinstance(ids, set):
                            ids = {ids}
                        concept_itemid_filter = (spec.column, ids)
                        if DEBUG_MODE:
                            logger.info(
                                "🎯 Concept-exact selector: %s IN %d values",
                                spec.column,
                                len(ids),
                            )
                        continue  # 继续处理，找 patient_id 过滤器
                    
                    if spec.op == FilterOp.IN and spec.column in id_columns:
                        patient_ids_filter = spec
                        
                        # 特殊处理：如果表是 hospital table 且过滤器是 stay_id 或 icustay_id
                        # 🔧 FIX 2026-01-26: 添加 mimic (MIMIC-III) 支持，使用 icustay_id
                        is_mimic_db = self.config.name in ['miiv', 'mimic_demo', 'mimic', 'nwicu']
                        is_id_filter = spec.column in ['stay_id', 'icustay_id']
                        if table_name in hospital_tables and is_mimic_db and is_id_filter:
                            try:
                                if verbose:
                                    logger.info(f"🔄 [{table_name}] Converting {spec.column} filters to hadm_id to optimise reading...")
                                
                                # 加载 icustays 获取映射
                                # MIMIC-III 使用 icustay_id，MIMIC-IV 使用 stay_id
                                id_col = 'icustay_id' if self.config.name in ('mimic', 'mimic_demo') else 'stay_id'
                                icustays_map = self.load_table(
                                    'icustays', 
                                    columns=[id_col, 'hadm_id'], 
                                    filters=[spec],
                                    verbose=False
                                )
                                icustays_df = icustays_map.dataframe()
                                
                                # 获取对应的 hadm_id 列表
                                valid_hadm_ids = icustays_df['hadm_id'].dropna().unique()
                                
                                if len(valid_hadm_ids) > 0:
                                    # 创建新的过滤器
                                    mapped_filter = FilterSpec(column='hadm_id', op=FilterOp.IN, value=valid_hadm_ids)
                                    patient_ids_filter = mapped_filter
                                    if verbose:
                                        logger.info(f"✅ [{table_name}] Mapping succeeded: {len(spec.value)} stay_ids -> {len(valid_hadm_ids)} hadm_ids")
                            except TYPED_VALUE_FAILURES:
                                raise  # a typed failure keeps its type (D10D)
                            except Exception as e:
                                # Left on stay_id, a hospital table without that
                                # column would come back empty for the batch.
                                raise RuntimeError(
                                    f"hospital_table_hadm_mapping_failed: {table_name} "
                                    f"({type(e).__name__}: {e})"
                                ) from e
                        
                        # 只在verbose模式下输出，且只输出一次
                        if verbose:
                            cache_key = f"_filter_logged_{table_name}"
                            if not hasattr(self, cache_key) or not getattr(self, cache_key, False):
                                if DEBUG_MODE:
                                    logger.debug(f"Detected patient-ID filter: {len(spec.value)} patients, column={spec.column}")
                                setattr(self, cache_key, True)
                        break

            frame = self._load_raw_frame(
                table_name, columns, 
                patient_ids_filter=patient_ids_filter,
                concept_itemid_filter=concept_itemid_filter,
                wide_table_value_columns=wide_table_value_columns  # 🚀 传递宽表value列用于NULL过滤
            )
            if frame.attrs.pop("_easyicu_unavailable_table", False) and requested_columns:
                declared = self.config.get_table(table_name).columns or {}
                dtypes = {
                    "col_character": "string",
                    "col_datetime": "datetime64[ns]",
                    "col_double": "float64",
                    "col_integer": "Int64",
                    "col_logical": "boolean",
                }
                for column in requested_columns:
                    if column in declared and column not in frame:
                        descriptor = declared[column]
                        spec = (
                            descriptor.get("spec")
                            if isinstance(descriptor, Mapping)
                            else None
                        )
                        frame[column] = pd.Series(dtype=dtypes.get(str(spec), "object"))

            # 应用过滤器，但跳过已经被 patient_ids_filter 处理的过滤器
            # 关键修复：如果 patient_ids_filter 被转换过（例如 stay_id → hadm_id），
            # 不应该再应用原始的 stay_id 过滤器（因为表没有 stay_id 列）
            if filters:
                for spec in filters:
                    # 跳过已经作为 patient_ids_filter 处理的过滤器
                    if patient_ids_filter is not None:
                        # 如果原始过滤器的列名和 patient_ids_filter 的列名不同，
                        # 说明过滤器被转换过（例如 stay_id → hadm_id）
                        if spec.column != patient_ids_filter.column and spec.op == FilterOp.IN:
                            # 检查是否是同类型的 ID 过滤器（都是 patient ID 类型）
                            id_columns_set = {'subject_id', 'icustay_id', 'hadm_id', 'stay_id',
                                             'admissionid', 'patientid', 'patientunitstayid',
                                             'CaseID', 'caseid'}  # 🔧 FIX 2026-01-26: 添加 SICdb CaseID
                            if spec.column in id_columns_set and patient_ids_filter.column in id_columns_set:
                                # 这个过滤器已经被转换处理了，跳过
                                if patient_ids_filter.column not in frame.columns:
                                    logger.warning(
                                        "Patient filter column %s is absent from %s; "
                                        "returning an empty table instead of widening scope",
                                        patient_ids_filter.column,
                                        table_name,
                                    )
                                    frame = frame.iloc[0:0].copy()
                                    break
                                continue
                        elif spec.column == patient_ids_filter.column and spec.op == patient_ids_filter.op:
                            # 完全相同的过滤器，已经在 _load_raw_frame 中处理，跳过
                            if patient_ids_filter.column not in frame.columns:
                                logger.warning(
                                    "Patient filter column %s is absent from %s; "
                                    "returning an empty table instead of widening scope",
                                    patient_ids_filter.column,
                                    table_name,
                                )
                                frame = frame.iloc[0:0].copy()
                                break
                            continue
                    
                    # 安全检查：只应用列存在的过滤器
                    if spec.column in frame.columns:
                        frame = spec.apply(frame)
                    elif spec.op == FilterOp.IN and spec.column not in frame.columns:
                        # ID 列不存在，但可能通过后续的 join 补全，暂时跳过
                        pass
            else:
                frame = frame.copy()

        defaults = table_cfg.defaults
        id_columns = (
            [defaults.id_var]
            if defaults.id_var and defaults.id_var in frame.columns
            else []
        )
        index_column = defaults.index_var if defaults.index_var in frame.columns else None
        time_columns = [
            column for column in defaults.time_vars if column in frame.columns
        ]
        value_column = defaults.val_var if defaults.val_var in frame.columns else None
        unit_column = defaults.unit_var if defaults.unit_var in frame.columns else None

        time_like_cols = set(time_columns)
        if index_column:
            time_like_cols.add(index_column)
        
        # AUMC source milliseconds become exact minutes. Flooring before
        # subtracting admittedat destroys short intervals and hour boundaries.
        if self.config.name == 'aumc':
            for column in time_like_cols:
                if column in frame.columns and pd.api.types.is_numeric_dtype(frame[column]):
                    frame[column] = pd.to_numeric(frame[column], errors='coerce') / 60000.0

        for column in time_like_cols:
            # 只有当列存在且不是numeric类型时才转换
            # 如果已经是numeric，可能是已经对齐过的小时数
            if column in frame.columns:
                values = frame[column]
                # Jinhua stores relative minute offsets.  A single blank token
                # makes Arrow infer some columns (notably orders.endtime_base)
                # as strings; parsing those strings as calendar datetimes turns
                # every valid duration into NaT.  Preserve the documented
                # relative-time axis when all non-blank values are numeric.
                if self.config.name == "jinhua" and not pd.api.types.is_numeric_dtype(
                    values
                ):
                    stripped = values.astype("string").str.strip()
                    populated = stripped.notna() & stripped.ne("")
                    numeric = pd.to_numeric(stripped.mask(~populated), errors="coerce")
                    if populated.any() and numeric.loc[populated].notna().all():
                        frame[column] = numeric
                        continue
                    numeric_count = int(numeric.loc[populated].notna().sum())
                    if numeric_count:
                        # Some rows parse as offsets and others do not: refuse
                        # rather than let the batch's rows pick the reading.
                        raise SourceTimeFormatError(
                            table_name,
                            column,
                            numeric=numeric_count,
                            other=int(populated.sum()) - numeric_count,
                        )
                if _native_urine_clock and column == "charttime" and not pd.api.types.is_datetime64_any_dtype(values):
                    numeric = pd.to_numeric(values, errors="coerce")
                    stays = self.load_table("icustays", columns=["icustay_id", "intime"]).data
                    origin = frame.icustay_id.map(stays.set_index("icustay_id").intime)
                    limit = pd.Timestamp.max.value // 1_000
                    # Allow for rounding up at the epoch candidate boundary.
                    epoch = numeric.abs().between(1e10, limit + 1, inclusive="right")
                    micros = numeric[epoch]
                    if not pd.api.types.is_numeric_dtype(values):
                        tokens = values[epoch].astype("string").str.strip()
                        integer = tokens.str.fullmatch(r"[+-]?[0-9]+", na=False)
                        micros = micros.astype("object")
                        micros.loc[integer] = tokens[integer].astype("int64")
                    micros = micros[micros.abs().le(limit)]
                    absolute = pd.to_datetime(micros, unit="us", errors="coerce")
                    dates = pd.to_datetime(values.mask(numeric.notna()), format="mixed", errors="coerce", utc=True)
                    nanos = (numeric.where(numeric.abs().le(1e10)) * 3.6e12).round()
                    offset = pd.to_timedelta(nanos.where(nanos.abs() < 2**63), unit="ns")
                    relative = pd.Series(origin.to_numpy() + offset.to_numpy(), index=values.index)
                    relative = relative.where(relative.ge(origin).eq(offset.ge(pd.Timedelta(0))))
                    values = dates.dt.tz_localize(None).fillna(absolute).fillna(relative)
                frame[column] = _coerce_datetime(values)

        # 🔧 FIX 2026-01-26: 支持 MIMIC-III 的 icustay_id
        # MIMIC-III 的 id 列是 icustay_id，需要补全
        target_id_col = 'icustay_id' if self.config.name in ('mimic', 'mimic_demo') else 'stay_id'
        if (
            defaults.id_var == 'hadm_id'
            and target_id_col in frame.columns
            and 'hadm_id' in frame.columns
        ):
            # A hospital table keyed by hadm_id may still carry the source's
            # own partial ICU-stay column (MIMIC-III prescriptions.icustay_id
            # is empty for 35% of rows: orders outside its own date rule).
            # The table's identifier is hadm_id, so stays are assigned by the
            # rolling join below, never by that partial column.
            frame = frame.drop(columns=[target_id_col])
        has_target_id = target_id_col in frame.columns and not frame[target_id_col].isna().all()

        if not has_target_id and 'hadm_id' in frame.columns:
            # ⚠️ 问题：对于 hospital tables (如 labevents), 原表没有 stay_id/icustay_id，需要通过 hadm_id join icustays 补全
            # 但 join 会引入该 hadm_id 的所有 stay_id (同一住院可能多次ICU入住)
            # 解决方案：在函数开始时已保存 original_stay_ids，join 后再过滤
            # 🔧 FIX 2026-02-07: 添加 services 表（用于 adm 概念）
            hospital_tables = ['prescriptions', 'labevents', 'microbiologyevents', 'emar', 'pharmacy', 'services']
            is_mimic_db = self.config.name in ['miiv', 'mimic_demo', 'mimic', 'nwicu']
            if table_name in hospital_tables and is_mimic_db:
                try:
                    # 🔍 提取当前的患者ID过滤器（stay_id/icustay_id 或 subject_id）
                    # 这样 icustays 只加载我们需要的患者，避免 join 时产生额外的匹配
                    icustays_filters = []
                    if filters:
                        for spec in filters:
                            # stay_id/icustay_id 或 subject_id 过滤器都可以用于过滤 icustays
                            if spec.column in ['stay_id', 'icustay_id', 'subject_id'] and spec.op == FilterOp.IN:
                                icustays_filters.append(spec)
                                if verbose:
                                    logger.debug(f"[{table_name}] Extracted patient-ID filter: {spec.column} IN ({len(spec.value)} values)")
                                # 不要 break，可能有多个过滤器
                    
                    # 加载 icustays 映射（需要 hadm_id, stay_id/icustay_id, subject_id）
                    # 如果有患者ID过滤器，传递给 icustays 以避免加载全表
                    if verbose:
                        logger.debug(f"[{table_name}] Loading icustays, filters={len(icustays_filters)}")
                    icustays_map = self.load_table(
                        'icustays', 
                        columns=['hadm_id', target_id_col, 'subject_id', 'intime', 'outtime'],  # 需要 intime 和 outtime 用于 rolling join
                        filters=icustays_filters if icustays_filters else None,
                        verbose=False
                    )
                    icustays_df = icustays_map.data if hasattr(icustays_map, 'data') else icustays_map
                    if verbose:
                        logger.debug(f"[{table_name}] icustays loaded: {len(icustays_df)} rows")
                    
                    # 🔥 CRITICAL FIX: 为了正确实现 rolling join，需要加载同一 hadm_id 下的所有 stays
                    # 当请求单个 stay 时，可能同一 hadm_id 有多个 ICU stays
                    # ricu 的 rolling join 需要知道所有 stays 的 intime 来正确分配数据
                    requested_hadm_ids = icustays_df['hadm_id'].unique().tolist()
                    if requested_hadm_ids and len(icustays_df) > 0:
                        # 加载这些 hadm_ids 对应的所有 stays（可能比请求的更多）
                        all_stays_for_hadms = self.load_table(
                            'icustays',
                            columns=['hadm_id', target_id_col, 'subject_id', 'intime', 'outtime'],
                            filters=[FilterSpec(column='hadm_id', op=FilterOp.IN, value=requested_hadm_ids)],
                            verbose=False
                        )
                        all_stays_df = all_stays_for_hadms.data if hasattr(all_stays_for_hadms, 'data') else all_stays_for_hadms
                        
                        # 检查是否有新增的 stays（同一 hadm_id 下的其他 stays）
                        if len(all_stays_df) > len(icustays_df):
                            if verbose:
                                logger.debug(f"[{table_name}] Found additional stays under the same hadm_id: {len(icustays_df)} → {len(all_stays_df)}")
                            # 使用完整的 stays 列表进行 join
                            icustays_df = all_stays_df
                    
                    # 保存原始行数用于日志
                    before_rows = len(frame)
                    
                    # JOIN 补全 stay_id/icustay_id（包含 intime 和 outtime 用于 rolling join）
                    # 注意：同一 hadm_id 可能对应多个 stay_id（多次 ICU 入住）
                    frame = frame.merge(
                        icustays_df[['hadm_id', target_id_col, 'intime', 'outtime']],
                        on='hadm_id',
                        how='inner',  # 只保留有 ICU 住院的记录
                        suffixes=('', '_icu')
                    )
                    
                    # 清理可能的重复列
                    icu_col_name = f'{target_id_col}_icu'
                    if icu_col_name in frame.columns:
                        # 如果原来有 id 列但是全 NaN，用新的替换
                        if target_id_col not in frame.columns or frame[target_id_col].isna().all():
                            frame[target_id_col] = frame[icu_col_name]
                        frame = frame.drop(columns=[icu_col_name], errors='ignore')
                    
                    after_join_rows = len(frame)
                    
                    # 🔥 CRITICAL FIX: 实现 ricu 的 rolling join 逻辑
                    # 
                    # ricu 使用 roll = -Inf, rollends = TRUE：
                    # - 关键发现：ricu 使用 **ICU outtime** 作为 rolling join 的 key！
                    # - roll = -Inf：向未来滚动，找 outtime >= charttime 的最近 stay
                    # - rollends = TRUE：边界外的数据也会被分配给最近的边界 stay
                    #
                    # 这意味着：
                    # - 如果 charttime < 第一个 stay 的 outtime，分配给第一个 stay
                    # - 如果 charttime >= 第一个 stay 的 outtime 但 < 第二个 stay 的 outtime，
                    #   分配给第二个 stay
                    # - 以此类推
                    #
                    # 当同一 hadm_id 有多个 stay_id 时，需要使用真正的 rolling join
                    time_col = None
                    # The table's own index is the fallback for tables with
                    # none of these columns (MIMIC-III prescriptions: startdate).
                    for cand in ['charttime', 'storetime', 'starttime', 'specimen_time', index_column]:
                        if cand in frame.columns:
                            time_col = cand
                            break
                    
                    if time_col and target_id_col in frame.columns and 'outtime' in frame.columns:
                        # 检查是否有同一 hadm_id 下的多个 stay_id/icustay_id
                        stays_per_hadm = frame.groupby('hadm_id')[target_id_col].nunique()
                        multi_stay_hadms = stays_per_hadm[stays_per_hadm > 1].index.tolist()
                        
                        if multi_stay_hadms:
                            if verbose:
                                logger.debug(f"[{table_name}] Detected {len(multi_stay_hadms)} hadm_ids with multiple {target_id_col}; running a rolling join (using outtime)")
                            
                            # 规范化时间列 - 统一为 datetime64[ns] 以兼容 merge_asof
                            def _normalize_datetime_ns(series: pd.Series) -> pd.Series:
                                """规范化datetime为ns精度，去时区"""
                                dt = pd.to_datetime(series, errors='coerce', utc=True)
                                if dt.dt.tz is not None:
                                    dt = dt.dt.tz_localize(None)
                                # 🔧 FIX: 统一转换为 datetime64[ns] 确保 merge_asof 兼容
                                return dt.astype('datetime64[ns]')
                            
                            frame[time_col] = _normalize_datetime_ns(frame[time_col])
                            if 'intime' in frame.columns:
                                frame['intime'] = _normalize_datetime_ns(frame['intime'])
                            frame['outtime'] = _normalize_datetime_ns(frame['outtime'])
                            
                            # 分离需要 rolling join 的数据和不需要的数据
                            single_stay_mask = ~frame['hadm_id'].isin(multi_stay_hadms)
                            single_stay_data = frame[single_stay_mask].copy()
                            multi_stay_data = frame[~single_stay_mask].copy()
                            
                            # 🔥 使用 pd.merge_asof 实现真正的 rolling join
                            # 首先，获取唯一的数据记录（去除 join 导致的重复）
                            data_cols = [c for c in multi_stay_data.columns 
                                        if c not in [target_id_col, 'intime', 'outtime']]
                            unique_data = multi_stay_data[data_cols].drop_duplicates()
                            
                            # 获取每个 hadm_id 的 stay 信息，按 outtime 排序
                            stay_cols = ['hadm_id', target_id_col, 'outtime']
                            if 'intime' in multi_stay_data.columns:
                                stay_cols.append('intime')
                            stay_info = multi_stay_data[stay_cols].drop_duplicates()
                            stay_info = stay_info.sort_values(['hadm_id', 'outtime'])
                            
                            # 🚀 OPT: 批量 merge_asof 替代 per-hadm_id 循环
                            # 使用 by='hadm_id' 一次完成所有多stay的rolling join
                            
                            # 过滤 NaN keys (merge_asof 要求无空值)
                            stay_info = stay_info.dropna(subset=['outtime'])
                            # A table indexed by a date but carrying a precise
                            # time (microbiologyevents: chartdate/charttime)
                            # rolls on the precise time; a row without it rolls
                            # on its date, as ricu does, instead of being dropped.
                            roll_col = '_stay_roll_time'
                            precise_and_dated = bool(
                                index_column
                                and index_column != time_col
                                and index_column in unique_data.columns
                            )
                            unique_data[roll_col] = unique_data[time_col]
                            if precise_and_dated:
                                unique_data[roll_col] = unique_data[roll_col].fillna(
                                    _normalize_datetime_ns(unique_data[index_column])
                                )
                            unique_data = unique_data.dropna(subset=[roll_col])

                            if unique_data.empty or stay_info.empty:
                                frame = single_stay_data
                            else:
                                # 排序: merge_asof 要求左右都按 key 排序
                                unique_data = unique_data.sort_values(roll_col)

                                merge_cols = ['hadm_id', target_id_col, 'outtime']
                                if 'intime' in stay_info.columns:
                                    merge_cols.append('intime')
                                stay_lookup = stay_info[merge_cols].drop_duplicates().sort_values('outtime')

                                merged = pd.merge_asof(
                                    unique_data,
                                    stay_lookup,
                                    left_on=roll_col,
                                    right_on='outtime',
                                    by='hadm_id',
                                    direction='forward',
                                    allow_exact_matches=True,
                                )

                                # ricu rolls such a table on its date, so a row a
                                # few hours after one stay's discharge stays with
                                # that stay. The precise roll hands it to the next
                                # stay, whose episode window may exclude it; keep
                                # it with the earlier stay when that stay's
                                # post-discharge allowance covers it and the next
                                # stay's pre-admission window does not.
                                if precise_and_dated and 'intime' in merged.columns:
                                    from .utils.time_units import (
                                        ICU_TIME_POST_DISCHARGE_HOURS,
                                        ICU_TIME_PRE_ADMISSION_HOURS,
                                    )
                                    previous = pd.merge_asof(
                                        merged[['hadm_id', roll_col]],
                                        stay_lookup[['hadm_id', target_id_col, 'outtime']].rename(
                                            columns={target_id_col: '_prev_stay', 'outtime': '_prev_out'}
                                        ),
                                        left_on=roll_col,
                                        right_on='_prev_out',
                                        by='hadm_id',
                                        direction='backward',
                                        allow_exact_matches=False,
                                    )
                                    previous.index = merged.index
                                    keep_previous = (
                                        merged[time_col].notna()
                                        & merged[target_id_col].notna()
                                        & previous['_prev_stay'].notna()
                                        & (
                                            merged[roll_col] - previous['_prev_out']
                                            <= pd.Timedelta(hours=ICU_TIME_POST_DISCHARGE_HOURS)
                                        )
                                        & (
                                            merged[roll_col]
                                            < merged['intime'] - pd.Timedelta(hours=ICU_TIME_PRE_ADMISSION_HOURS)
                                        )
                                    )
                                    if keep_previous.any():
                                        merged.loc[keep_previous, target_id_col] = previous.loc[keep_previous, '_prev_stay']
                                        merged.loc[keep_previous, 'outtime'] = previous.loc[keep_previous, '_prev_out']
                                merged = merged.drop(columns=[roll_col])
                                
                                # rollends = TRUE: 未匹配行分配给每个 hadm_id 的最后一个 stay
                                unmatched = merged[target_id_col].isna()
                                if unmatched.any():
                                    last_stays = stay_lookup.groupby('hadm_id').last()
                                    merged.loc[unmatched, target_id_col] = (
                                        merged.loc[unmatched, 'hadm_id'].map(last_stays[target_id_col])
                                    )
                                    merged.loc[unmatched, 'outtime'] = (
                                        merged.loc[unmatched, 'hadm_id'].map(last_stays['outtime'])
                                    )
                                
                                merged[target_id_col] = merged[target_id_col].astype(int)
                                frame = pd.concat([single_stay_data, merged], ignore_index=True)
                            
                            if verbose:
                                logger.debug(f"[{table_name}] rolling join finished: {after_join_rows} → {len(frame)} rows")
                    
                    # 清理临时的 intime 和 outtime 列
                    for col in ['intime', 'outtime']:
                        if col in frame.columns:
                            frame = frame.drop(columns=[col], errors='ignore')
                    
                    after_rows = len(frame)
                    
                    # ✅ 关键修复：join 后必须再次应用原始 stay_id/icustay_id 过滤
                    # 因为 join 可能产生了额外的 stay_ids (同一 subject 或 hadm_id 的多个 ICU stays)
                    # 
                    # 三种情况：
                    # 1. 如果原始过滤器是 stay_id/icustay_id，使用保存的 original_stay_ids
                    # 2. 如果原始过滤器是 subject_id，从 FilterSpec.metadata 中提取原始 stay_id
                    # 3. 从 icustays_filters 中查找
                    target_stay_ids = original_stay_ids
                    
                    if not target_stay_ids and icustays_filters:
                        for spec in icustays_filters:
                            if spec.column in ['stay_id', 'icustay_id'] and spec.op == FilterOp.IN:
                                target_stay_ids = set(spec.value)
                                if verbose:
                                    logger.debug(f"[{table_name}] From {spec.column} filter obtained: {len(target_stay_ids)} stays")
                                break
                            elif spec.column == 'subject_id' and spec.op == FilterOp.IN:
                                # 从 metadata 中提取原始 stay_ids
                                if spec.metadata and 'original_stay_ids' in spec.metadata:
                                    target_stay_ids = set(spec.metadata['original_stay_ids'])
                                    if verbose:
                                        logger.debug(f"[{table_name}] Obtained the original value from the subject_id filter metadata: {target_id_col}: {len(target_stay_ids)} stays")
                                    break
                    
                    if target_stay_ids:
                        before_filter = len(frame)
                        if target_id_col in frame.columns:
                            frame = frame[frame[target_id_col].isin(target_stay_ids)]
                            if verbose:
                                logger.debug(
                                    f"[{table_name}] Applying {target_id_col} filter: {before_filter} rows -> {len(frame)} rows "
                                    f"(kept {len(target_stay_ids)} target {target_id_col})"
                                )
                        else:
                            if verbose:
                                logger.warning(f"[{table_name}] Still no {target_id_col} column after the join; cannot apply the filter")
                    
                    # 记录补全操作
                    if verbose and before_rows != after_rows:
                        logger.info(
                            "Table %s: filled %s via hadm_id (%d -> %d rows)",
                            table_name,
                            target_id_col,
                            before_rows,
                            after_rows
                        )
                    
                    # ✅ 关键修复：补全 stay_id 后，更新 id_columns
                    # 这样下游 concept.py 会保留 stay_id 列而不是只保留 subject_id
                    if 'stay_id' in frame.columns:
                        id_columns = ['stay_id']
                        if verbose:
                            logger.debug(f"[{table_name}] Filled {target_id_col} then updated id_columns: subject_id -> {target_id_col}")
                        
                except TYPED_VALUE_FAILURES:
                    raise  # a typed failure keeps its type (D10D)
                except Exception as e:
                    # A half-joined frame (no stay column, or rows not yet
                    # deduplicated to the target stays) must not be returned.
                    raise RuntimeError(
                        f"hospital_table_stay_id_fill_failed: {table_name} -> {target_id_col} "
                        f"({type(e).__name__}: {e})"
                    ) from e

        if verbose and logger.isEnabledFor(logging.INFO):
            id_label = id_columns[0] if id_columns else defaults.id_var or "N/A"
            (
                frame[id_label].nunique()
                if id_label in frame.columns
                else "N/A"
            )
            # 减少日志输出，只在 DEBUG 模式下显示
            if DEBUG_MODE:
                logger.debug(
                    "Table %s: %d rows, %d %s",
                    table_name,
                    len(frame),
                    frame[id_label].nunique() if id_label in frame.columns else 0,
                    id_label,
                )

        if eicu_io:
            from .concept.eicu_io import deduplicate_io

            frame = deduplicate_io(frame)

        return ICUTable(
            data=frame,
            id_columns=id_columns,
            index_column=index_column,
            value_column=value_column,
            unit_column=unit_column,
            time_columns=time_columns,
        )

    def _load_raw_frame(
        self,
        table_name: str,
        columns: Optional[Iterable[str]],
        patient_ids_filter: Optional[FilterSpec] = None,
        concept_itemid_filter: Optional[Tuple[str, set]] = None,  # 🚀 概念特定 itemid 过滤器
        wide_table_value_columns: Optional[List[str]] = None,  # 🚀 宽表value列用于NULL过滤
    ) -> pd.DataFrame:
        # 🔍 调试日志：显示请求的列（仅在DEBUG级别显示）
        if columns:
            logger.debug(f"_load_raw_frame: table={table_name}, columns={list(columns)}")

        if (
            patient_ids_filter is not None
            and patient_ids_filter.op == FilterOp.IN
            and not patient_ids_filter._value_set
        ):
            return pd.DataFrame(columns=list(columns) if columns else [])

        if concept_itemid_filter is not None and not concept_itemid_filter[1]:
            return pd.DataFrame(columns=list(columns) if columns else [])
        
        # 🚀 OPTIMIZATION: 缓存键不包含patient_ids_filter以实现跨概念共享
        # 对于同一批患者的多个概念加载,只在第一次读取表,后续从缓存中过滤
        # 这将chartevents等大表的加载从N次(每概念一次)减少到1次
        # 🔧 FIX: inputevents 现在也可以缓存，因为 key 中包含了 filter 信息
        # 之前排除 inputevents 是因为担心 subject_id→stay_id 映射问题
        # 但实际上 inputevents 表有 stay_id 列，可以直接过滤
        # 🔧 HiRID observations: 由于概念特定的 itemid 过滤，不同概念有不同数据，禁用缓存
        # 🔧 FIX: 分桶目录(numericitems_bucket等)也需要禁用缓存或包含itemid在key中
        skip_cache_tables = ['microbiologyevents', 'admissions', 'observations']  # 添加 observations
        enable_caching = self.enable_cache and table_name not in skip_cache_tables
        
        # 🔧 FIX: 如果表是经过过滤加载的，必须将filter包含在cache key中
        # 否则不同批次的加载会混淆
        filter_key = None
        if patient_ids_filter:
            val = patient_ids_filter.value
            if isinstance(val, (list, tuple)):
                val = tuple(val)
            elif isinstance(val, set):
                val = tuple(sorted(val))
            elif hasattr(val, 'tolist'):  # numpy array
                val = tuple(val.tolist())
            # 包含列名和操作符，确保唯一性
            filter_key = (patient_ids_filter.column, patient_ids_filter.op, val)

        # 🔧 FIX: 分桶读取时，concept_itemid_filter 也需要加入缓存key
        # 否则不同概念（不同itemid）会错误共享缓存
        itemid_filter_key = None
        if concept_itemid_filter:
            col, ids = concept_itemid_filter
            itemid_filter_key = (col, tuple(sorted(ids)))

        cache_key = (table_name, tuple(sorted(columns)) if columns else None, filter_key, itemid_filter_key)
        
        # 检查缓存
        from .storage_binding import capturing_consumed

        cached_frame = None
        if enable_caching:
            with self._lock:
                cached_frame = self._table_cache.get(cache_key)
                cached_sources = self._table_cache_sources.get(cache_key)
            # A payload is served only after its owner revalidates every source
            # it was read from (D14D); a hit records them again, CSV included.
            # A source this run already bound that changed or vanished raises.
            if cached_frame is not None and (
                cached_sources is None
                or not storage_layout.revalidate_payload(self, *cached_sources)
            ):
                cached_frame = None

        if cached_frame is not None:
            # A marker written after the read (.seal_REFUSED) is not served from memory.
            assert_source_published(self, table_name, formal=False)
            # 🚀 OPTIMIZATION: 从缓存中取数据后再应用patient过滤
            # 这样多个概念可以共享同一个缓存的表副本
            # ⚡ 性能优化: 避免copy(),直接返回过滤后的视图
            logger.debug(f"Loaded from cache: table={table_name}, cached_columns={list(cached_frame.columns)}")
            if patient_ids_filter:
                # 如果缓存的key已经包含了filter，那么cached_frame已经是过滤过的了
                # 但为了安全起见（或者如果filter_key逻辑有变），再次检查
                # 如果filter_key存在，说明cached_frame已经是针对该filter的子集
                # 此时再次应用filter应该是安全的（no-op）
                return patient_ids_filter.apply(cached_frame)
            # 如果不需要过滤，返回切片视图而非副本
            return cached_frame[:]

        with capturing_consumed():
            return self._load_raw_frame_uncached(
                table_name, columns, patient_ids_filter, concept_itemid_filter,
                wide_table_value_columns, enable_caching, cache_key,
            )

    def _load_raw_frame_uncached(
        self,
        table_name: str,
        columns: Optional[Iterable[str]],
        patient_ids_filter: Optional[FilterSpec],
        concept_itemid_filter: Optional[Tuple[str, set]],
        wide_table_value_columns: Optional[List[str]],
        enable_caching: bool,
        cache_key: tuple,
    ) -> pd.DataFrame:
        """The read behind :meth:`_load_raw_frame`'s payload cache.

        It runs inside ``capturing_consumed``: a cached payload is stored with
        the files it was read from (D10D warm-cache sources).
        """
        loader = self._table_sources.get(table_name)
        # A registered source is the caller's own file; a disk loader is
        # bound to the storage policy's validated file set.
        disk_loader = loader is None
        dataset_cfg = self._dataset_sources.get(table_name)
        if loader is None and dataset_cfg is not None:
            frame = self._read_dataset(table_name, dataset_cfg, columns, patient_ids_filter)
        elif loader is None:
            loader = self._resolve_loader_from_disk(table_name)

            # 如果解析失败，返回空 DataFrame（兼容性处理，避免阻断整个流程）
            if loader is None:
                # A table the conversion manifest lists is not "absent": it
                # raises table_scan_files_missing here (delta17w case 1). A
                # table this run already read and bound is missing, not absent
                # (storage_source_missing), with or without a warm payload.
                seen = storage_layout.resolve_table_files(self, table_name, consume=False)
                if seen:
                    raise storage_layout.TableScanError(
                        "table_scan_loader_mismatch", table_name,
                        f"the storage policy resolves {len(seen)} files the reader did not find",
                    )
                # Unlisted, or no manifest: absent may give empty, never
                # silently. The record is written before the empty return or
                # the MissingTableSourceError below (delta17w case 2).
                storage_layout.record_table_unavailable(self, table_name)
                # 对于miiv数据源，如果表在配置中定义了但文件不存在，返回空DataFrame
                # 这允许在demo数据中缺少某些表时继续运行
                if self.config.name == 'miiv' and table_name in self.config.tables:
                    logger.warning(f"Table {table_name} not found on disk, returning empty DataFrame")
                    # 返回空DataFrame，保持与配置中表结构一致的列
                    table_cfg = self.config.get_table(table_name)
                    defaults = table_cfg.defaults
                    # 尝试从配置中获取预期的列
                    expected_cols = []
                    if defaults.id_var:
                        expected_cols.append(defaults.id_var)
                    if defaults.index_var:
                        expected_cols.append(defaults.index_var)
                    if defaults.val_var:
                        expected_cols.append(defaults.val_var)
                    if defaults.unit_var:
                        expected_cols.append(defaults.unit_var)
                    if defaults.time_vars:
                        expected_cols.extend(defaults.time_vars)

                    # 返回空DataFrame，避免抛出错误
                    empty = pd.DataFrame(columns=list(dict.fromkeys(expected_cols)) or ["index"])
                    empty.attrs["_easyicu_unavailable_table"] = True
                    return empty

                raise MissingTableSourceError(
                    f"No table source registered for '{table_name}' "
                    f"in data source '{self.config.name}'"
                )
        if callable(loader):
            frame = loader()
        elif (
            disk_loader and loader is not None
            and self.config.name == 'mimic' and table_name == 'chartevents'
            and str(loader).lower().endswith(('.csv', '.csv.gz'))
            and concept_itemid_filter is not None
        ):
            # The owner decides whether CSV is eligible. Its selected loader
            # still needs the strict MIMIC parser: item filtering, full-schema
            # validation and VALUE-as-text must precede the generic CSV path.
            csv_path = Path(loader)
            storage_layout.csv_table_scan(self, table_name, csv_path)
            frame = self._read_mimic3_csv_fallback(
                csv_path=csv_path, columns=columns,
                itemid_filter=concept_itemid_filter,
                patient_ids_filter=patient_ids_filter,
            )
        elif loader is not None:
            frame = self._read_file(
                Path(loader), columns, 
                patient_ids_filter=patient_ids_filter, 
                table_name=table_name,
                concept_itemid_filter=concept_itemid_filter,  # 🚀 传递概念特定过滤器
                wide_table_value_columns=wide_table_value_columns,  # 🚀 传递宽表value列用于NULL过滤
                disk_loader=disk_loader,
            )

        # 🔧 FIX 2026-02-07: MIMIC-III 专用列名小写化
        # MIMIC-III 的 CSV/parquet 文件使用大写列名（SUBJECT_ID, CHARTTIME 等）
        # 但 ricu 字典配置期望小写列名（subject_id, charttime 等）
        # 注意：SICdb 使用混合大小写列名（CaseID, Val），不能被小写化！
        db_name = getattr(self.config, 'name', '') if hasattr(self, 'config') else ''
        should_lowercase = db_name in ('mimic', 'mimic_demo')
        
        if should_lowercase and hasattr(frame, 'columns'):
            frame.columns = [c.lower() if isinstance(c, str) else c for c in frame.columns]

        frame = drop_mimic_chart_errors(frame, db_name, table_name)
        columns = mimic_source_columns(db_name, table_name, columns, frame.columns)
        from .scores.urine_output import available_source_columns

        columns = available_source_columns(columns, frame.columns, db_name, table_name)
        if columns is not None:
            if should_lowercase:
                # MIMIC-III: 列名匹配时也转为小写
                columns_lower = [c.lower() if isinstance(c, str) else c for c in columns]
                missing = set(columns_lower) - set(frame.columns)
                if missing:
                    raise KeyError(
                        f"Columns {sorted(missing)} not found in table '{table_name}'"
                    )
                frame = frame[list(columns_lower)]
            else:
                # 其他数据库: 保持原始列名
                missing = set(columns) - set(frame.columns)
                if missing:
                    raise KeyError(
                        f"Columns {sorted(missing)} not found in table '{table_name}'"
                    )
                frame = frame[list(columns)]
        
        # 🚀 OPTIMIZATION: 缓存完整表(未经patient过滤)以实现跨概念共享
        # patient过滤在从缓存读取时应用(见上面cached_frame分支)
        # ⚡ 性能优化: 缓存原始frame，返回过滤后的结果
        # 不缓存需要特殊处理的表（labevents/admissions等）
        if enable_caching:
            # 缓存原始未过滤的表
            self._cache_raw_frame(cache_key, frame)
        
        # 应用patient过滤(如果有)
        if patient_ids_filter:
            return patient_ids_filter.apply(frame)
        
        # 未过滤且未缓存时返回切片
        return frame[:] if self.enable_cache else frame

    def _cache_raw_frame(self, cache_key: tuple, frame: pd.DataFrame) -> None:
        """Keep a raw payload with the files it was read from.

        A payload read from a racily clean file (changed within the stat
        window of the read) is not kept: its stat identity cannot tell a
        later same-stat rewrite from the bytes read (B-D17D-CONTENT).
        """
        from .storage_binding import captured_racily_clean, current_capture

        captured = current_capture()
        if captured is not None and captured_racily_clean(captured):
            return
        identity = (
            None if captured is None else storage_layout.payload_identity(self, captured)
        )
        with self._lock:
            self._table_cache[cache_key] = frame
            self._table_cache_sources[cache_key] = (
                None if captured is None else (identity, captured)
            )

    def resolve_bucket_directory(self, table_name: str) -> Optional[Path]:
        """Return a partitioned table directory through the public layout contract."""

        return self._resolve_bucket_directory(table_name)

    def resolve_flat_parquet_directory(self, table_name: str) -> Optional[Path]:
        """Return a flat parquet directory through the public layout contract."""

        return self._resolve_flat_parquet_directory(table_name)

    def resolve_loader_from_disk(
        self, table_name: str
    ) -> Optional[Callable[[], pd.DataFrame] | Path]:
        """Resolve a disk loader through the public concept storage contract."""

        return self._resolve_loader_from_disk(table_name)

    def has_table_source(self, table_name: str) -> bool:
        """Check for a registered, configured dataset, or on-disk table source."""
        return (
            self._table_sources.get(table_name) is not None
            or table_name in self._dataset_sources
            or self.resolve_loader_from_disk(table_name) is not None
        )

    def _resolve_bucket_directory(self, table_name: str) -> Optional[Path]:
        """Return the bucket selected by the shared, complete decision owner."""
        decision = storage_layout.table_decision(self, table_name)
        storage_layout.refuse_broken_presence(table_name, decision)
        return decision.loader if decision.layout == "bucket" else None

    def resolve_target_files(
        self, table_name: str, selector_column: Optional[str] = None,
        selector_values: Optional[Iterable[object]] = None,
        *, loader: Optional[Path] = None,
        stay_column: Optional[str] = None,
        stay_values: Optional[Iterable[object]] = None,
        consume: bool = True,
    ) -> Tuple[Path, ...]:
        """Resolve table + selector through the single storage policy owner.

        ``stay_column``/``stay_values`` are the caller's direct stay predicate
        (``column IN values``), used to narrow a variable × stay layout. The
        result is recorded as consumed; a precheck or probe passes
        ``consume=False``.
        """
        return storage_layout.resolve_table_files(
            self, table_name, selector_column, selector_values, loader=loader,
            stay_column=stay_column, stay_values=stay_values, consume=consume,
        )

    def _resolve_flat_parquet_directory(self, table_name: str) -> Optional[Path]:
        """Return the owner's explicit flat directory variant, with shared refusals."""
        decision = storage_layout.table_decision(self, table_name, flat_variant=True)
        storage_layout.refuse_broken_presence(table_name, decision)
        if decision.layout == "flat" and decision.loader is not None and decision.loader.is_dir():
            with self._lock:
                self._flat_parquet_dir_cache[str(table_name).lower()] = decision.loader
            return decision.loader
        return None

    def _reconcile_loader(self, table_name: str, loader):
        """Compatibility wrapper: disk loader choices belong to the owner."""
        if not self.base_path or callable(loader):
            return loader
        return self._resolve_loader_from_disk(table_name)

    def _resolve_loader_from_disk(self, table_name: str) -> Optional[Callable[[], pd.DataFrame] | Path]:
        decision = storage_layout.table_decision(self, table_name)
        storage_layout.refuse_broken_presence(table_name, decision)
        return decision.loader

    def _resolve_loader_candidate(self, table_name: str) -> Optional[Callable[[], pd.DataFrame] | Path]:
        """Compatibility entry point for the shared source decision."""
        return self._resolve_loader_from_disk(table_name)

    def _get_minimal_columns(self, table_name: str) -> Optional[List[str]]:
        """获取表的最小必要列集（性能优化）"""
        return MINIMAL_COLUMNS.get(table_name)
    
    def _read_file(
        self, path: Path, columns: Optional[Iterable[str]], 
        patient_ids_filter: Optional[FilterSpec] = None, 
        table_name: Optional[str] = None,
        concept_itemid_filter: Optional[Tuple[str, set]] = None,  # 🚀 概念特定 itemid 过滤器
        wide_table_value_columns: Optional[List[str]] = None,  # 🚀 宽表value列用于NULL过滤
        disk_loader: bool = False,
    ) -> pd.DataFrame:
        # Every Parquet backend below reads the storage policy's validated
        # file set for a table resolved from disk (single file, flat
        # directory, bucket), never its own listing of ``path``.
        scan_loader = path if disk_loader and table_name else None
        if (
            patient_ids_filter is not None
            and patient_ids_filter.op == FilterOp.IN
            and not patient_ids_filter._value_set
        ):
            return pd.DataFrame(columns=list(columns) if columns else [])

        # 🚀 大表 itemid 预过滤配置
        # 检测是否为需要 itemid 过滤的大表
        # 🔧 2024-12-02: 重新启用白名单过滤，白名单已包含所有 sofa2-dict.json 中定义的 itemid
        itemid_filter_config = None
        db_name = self.config.name

        if db_name in {"eicu", "eicu_demo"} and table_name == "intakeoutput" and (path.is_dir() or path.suffix.lower() in {".parquet", ".pq"}):
            from .concept.eicu_io import read_io_parquet

            files = (self.resolve_target_files(table_name, loader=scan_loader)
                     if scan_loader is not None else None)
            return read_io_parquet(
                path, columns, patient_ids_filter, concept_itemid_filter, files=files,
            )
        
        # 🚀 优先使用概念特定的 itemid 过滤器（精确过滤，性能最佳）
        # 如果传入了 concept_itemid_filter，直接使用，跳过全局白名单
        if concept_itemid_filter:
            itemid_filter_config = concept_itemid_filter
            if DEBUG_MODE:
                col, ids = concept_itemid_filter
                logger.info(f"🎯 Using concept-specific filter: {col} IN {len(ids)} IDs (exact mode)")
        elif db_name == 'aumc' and table_name == 'numericitems':
            # AUMC numericitems: 80GB → 约5GB
            itemid_filter_config = ('itemid', AUMC_NUMERICITEMS_ITEMIDS)
        elif db_name == 'miiv' and table_name == 'chartevents':
            # MIIV chartevents: 11GB
            itemid_filter_config = ('itemid', MIIV_CHARTEVENTS_ITEMIDS)
        elif db_name == 'mimic_demo' and table_name == 'chartevents':
            itemid_filter_config = ('itemid', MIMIC_DEMO_CHARTEVENTS_ITEMIDS)
        elif db_name == 'miiv' and table_name == 'labevents':
            # MIIV labevents: 8GB
            itemid_filter_config = ('itemid', MIIV_LABEVENTS_ITEMIDS)
        elif db_name == 'mimic_demo' and table_name == 'labevents':
            itemid_filter_config = ('itemid', MIMIC_DEMO_LABEVENTS_ITEMIDS)
        elif db_name == 'hirid' and table_name == 'observations':
            # 🚀 HiRID observations: 7.77亿行 (~72GB) → 大幅减少
            # 使用 variableid 过滤只加载概念字典中定义的变量
            itemid_filter_config = ('variableid', HIRID_OBSERVATIONS_VARIABLEIDS)
        
        # Handle directory (partitioned data)
        resolved_files = None
        if path.is_dir() and scan_loader is not None and db_name in {'mimic', 'mimic_demo', 'miiv'}:
            filter_col, filter_ids = itemid_filter_config or (None, None)
            stay_col, stay_ids = _direct_stay_predicate(patient_ids_filter)
            resolved_files = self.resolve_target_files(
                table_name, filter_col, filter_ids, loader=scan_loader,
                stay_column=stay_col, stay_values=stay_ids,
            )
        # Retain optional quality fields before a backend/fallback can lose
        # table context. Inspection and consumption use the same resolved set.
        columns = mimic_disk_columns(self, path, table_name, columns, files=resolved_files)
        if path.is_dir():
            if DEBUG_MODE:
                logger.debug(f"Reading partition directory: {path.name}, requested columns: {list(columns) if columns else 'all columns'}")
            # 🚀 优先使用 DuckDB（单患者/小批量查询快 5-6 倍）
            # 对于大批量患者（>100），PyArrow 的并行读取更优
            use_duckdb = True
            if patient_ids_filter and patient_ids_filter.value:
                values = patient_ids_filter.value
                if isinstance(values, (list, tuple, set, pd.Series)):
                    n_patients = len(values)
                    if n_patients > 100:
                        # 🔧 FIX 2026-05-11: 对于 itemid 分桶的目录（如 HiRID observations_bucket），
                        # DuckDB 路径支持按 itemid→bucket 精准选择文件，只读 1-2 个桶；
                        # 而 PyArrow 的 `_read_partitioned_data_optimized` 会扫描所有桶。
                        # 对 HiRID 200-patient 呼吸模块，这导致 ~500s → ~10s 的差距。
                        # 因此仅对「非桶化且带 itemid 过滤不强」的情况才回退 PyArrow。
                        has_bucket_layout = False
                        if itemid_filter_config:
                            try:
                                _nb, _files_by_bucket = self._get_bucket_layout(path)
                                has_bucket_layout = bool(_files_by_bucket)
                            except storage_layout.StorageIntegrityError:
                                raise
                            except Exception:
                                has_bucket_layout = False
                        use_duckdb = has_bucket_layout
            
            if use_duckdb:
                return self._read_partitioned_data_duckdb(
                    path, columns, patient_ids_filter, 
                    itemid_filter_config=itemid_filter_config, 
                    table_name=table_name,
                    wide_table_value_columns=wide_table_value_columns,  # 🚀 传递宽表value列用于NULL过滤
                    scan_loader=scan_loader,
                    resolved_files=resolved_files,
                )
            else:
                return self._read_partitioned_data_optimized(
                    path, columns, patient_ids_filter, itemid_filter_config=itemid_filter_config,
                    table_name=table_name, scan_loader=scan_loader,
                    resolved_files=resolved_files,
                )
        
        suffix = path.suffix.lower()
        lower_name = path.name.lower()
        from .scores.urine_output import optional_availability_projection

        columns = optional_availability_projection(path, columns, db_name, table_name)

        if suffix == ".csv" or lower_name.endswith(".csv.gz"):
            if scan_loader is not None:
                storage_layout.csv_table_scan(self, table_name, path)
            if db_name == "mimic" and table_name == "chartevents":
                return self._read_mimic3_csv_fallback(
                    path, columns, concept_itemid_filter, patient_ids_filter, table_name=table_name,
                )
            read_columns = list(columns) if columns else None
            filter_column = patient_ids_filter.column if patient_ids_filter else None

            try:
                header = pd.read_csv(path, nrows=0).columns.tolist()
                name_by_lower = {
                    str(name).lower(): name
                    for name in header
                    if isinstance(name, str)
                }
                if read_columns is not None:
                    mapped_columns = []
                    for col in read_columns:
                        mapped = name_by_lower.get(str(col).lower(), col)
                        if mapped not in mapped_columns:
                            mapped_columns.append(mapped)
                    read_columns = mapped_columns
                if filter_column is not None:
                    filter_column = name_by_lower.get(str(filter_column).lower(), filter_column)
                    if read_columns is not None and filter_column not in read_columns:
                        read_columns.append(filter_column)
            except Exception:
                pass

            df = pd.read_csv(path, usecols=read_columns, low_memory=False)
            if patient_ids_filter and patient_ids_filter.op == FilterOp.IN and filter_column in df.columns:
                if filter_column != patient_ids_filter.column:
                    df = df.rename(columns={filter_column: patient_ids_filter.column})
                df = patient_ids_filter.apply(df)
            return df
        
        # Preferred: Parquet format
        if suffix in {".parquet", ".pq"}:
            if scan_loader is not None:
                (path,) = self.resolve_target_files(table_name, loader=scan_loader)
            def _resolve_parquet_columns_and_filter():
                read_columns = list(columns) if columns else None
                filter_column = patient_ids_filter.column if patient_ids_filter else None
                if self.config.name not in ("mimic", "mimic_demo"):
                    return read_columns, filter_column
                try:
                    import pyarrow.parquet as pq
                    schema_names = list(pq.ParquetFile(path).schema_arrow.names)
                except Exception:
                    return read_columns, filter_column
                name_by_lower = {
                    str(name).lower(): name
                    for name in schema_names
                    if isinstance(name, str)
                }
                if read_columns is not None:
                    read_columns = [
                        name_by_lower.get(str(col).lower(), col)
                        for col in read_columns
                    ]
                if filter_column is not None:
                    filter_column = name_by_lower.get(str(filter_column).lower(), filter_column)
                return read_columns, filter_column

            read_columns, filter_column = _resolve_parquet_columns_and_filter()
            # 🚀 使用PyArrow过滤器优化大文件读取
            if patient_ids_filter and patient_ids_filter.op == FilterOp.IN:
                try:
                    import pyarrow.parquet as pq
                    import pyarrow as pa
                    # ⚡ 使用预计算的set
                    target_ids = list(patient_ids_filter._value_set)
                    
                    # 使用PyArrow读取并过滤 - 使用 DNF 格式
                    tbl = pq.read_table(
                        path,
                        columns=read_columns,
                        filters=[[(filter_column, 'in', target_ids)]]
                    )
                    df = _arrow_to_pandas_compat(tbl)
                    del tbl
                except (ImportError, Exception):
                    # 如果PyArrow过滤失败，回退到pandas后过滤
                    import pyarrow.parquet as _pq2
                    _tbl2 = _pq2.read_table(path, columns=read_columns)
                    df = _arrow_to_pandas_compat(_tbl2)
                    del _tbl2
                    if filter_column in df.columns:
                        if filter_column != patient_ids_filter.column:
                            df = df.rename(columns={filter_column: patient_ids_filter.column})
                        df = patient_ids_filter.apply(df)
            else:
                import pyarrow.parquet as _pq3
                _tbl3 = _pq3.read_table(path, columns=read_columns)
                df = _arrow_to_pandas_compat(_tbl3)
                del _tbl3
            
            # 处理重复列名（如果存在）
            if df.columns.duplicated().any():
                import pandas.io.common
                df.columns = pandas.io.common.dedup_names(df.columns, is_potential_multiindex=False)
            return df
        
        raise ValueError(
            f"Unsupported file format '{path.suffix}' for {path.name}. Only Parquet format is supported."
        )
    
    def _compute_target_buckets(self, itemids: set, num_buckets: int, duckdb_module, *, key_type: Optional[str] = None) -> set:
        """使用 DuckDB hash 计算 itemid 对应的目标桶 ID
        
        必须使用 DuckDB 的 hash() 函数，因为分桶时使用的是 DuckDB hash。
        Python 的 hash() 函数与 DuckDB 不一致！
        
        Args:
            itemids: itemid 集合
            num_buckets: 总桶数
            duckdb_module: 已导入的 duckdb 模块
            
        Returns:
            目标桶 ID 集合
        """
        bucket_count = int(num_buckets)
        itemid_list = sorted(itemids, key=lambda item: (type(item).__name__, str(item)))
        normalized_items = tuple(self._bucket_item_cache_key(item) for item in itemid_list)
        cache_key = (bucket_count, key_type, normalized_items)
        with self._lock:
            cached = self._bucket_hash_cache.get(cache_key)
        if cached is not None:
            return set(cached)

        cached_buckets = set()
        missing_items = []
        with self._lock:
            for item in itemid_list:
                item_key = (bucket_count, key_type, self._bucket_item_cache_key(item))
                cached_bucket = self._bucket_hash_item_cache.get(item_key)
                if cached_bucket is None:
                    missing_items.append(item)
                else:
                    cached_buckets.add(cached_bucket)

        computed_buckets = set()
        conn = _get_duckdb_connection()
        try:
            if missing_items:
                if key_type is not None and key_type not in storage_layout.KEY_TYPES:
                    raise ValueError("unsupported bucket key type")
                parameter = "?" if key_type is None else f"CAST(? AS {key_type}[])"
                conn.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE items AS
                    SELECT row_number() OVER () - 1 AS _easyicu_ord, itemid
                    FROM (SELECT UNNEST({parameter}) AS itemid)
                    """,
                    [missing_items],
                )
                result = conn.execute(
                    f"SELECT _easyicu_ord, hash(itemid) % {bucket_count} FROM items"
                ).fetchall()
                bucket_by_ord = {int(row[0]): row[1] for row in result}
                with self._lock:
                    for idx, item in enumerate(missing_items):
                        bucket = bucket_by_ord[idx]
                        computed_buckets.add(bucket)
                        self._bucket_hash_item_cache[
                            (bucket_count, key_type, self._bucket_item_cache_key(item))
                        ] = bucket

            buckets = frozenset(cached_buckets | computed_buckets)
            with self._lock:
                self._bucket_hash_cache[cache_key] = buckets
            return set(buckets)
        except Exception:
            raise

    @staticmethod
    def _bucket_item_cache_key(item: object) -> Tuple[str, str, str, str]:
        item_type = type(item)
        return (item_type.__module__, item_type.__qualname__, str(item), repr(item))

    def _get_bucket_layout(self, bucket_dir: Path) -> Tuple[int, Dict[int, Tuple[Path, ...]]]:
        """Read the validated contract; never infer a modulus or write metadata."""
        root = Path(bucket_dir)
        if not root.name.endswith("_bucket") and not (root / storage_layout.MANIFEST).exists() and not any(root.glob("bucket_id=*")):
            return 0, {}
        layout = storage_layout.read_bucket_contract(
            root, allow_legacy=self.config.name == "aumc", cache=self._bucket_layout_cache,
        )
        return layout.modulus, layout.files_by_bucket

    def get_bucket_files_for_ids(
        self, bucket_dir: Path, itemids: Iterable[object], duckdb_module,
        *, selector_column: Optional[str] = None,
    ) -> Tuple[set, int, Tuple[Path, ...]]:
        """Compatibility facade; pruning requires an explicit selector column."""
        if selector_column is None:
            return self._get_bucket_files_for_ids(bucket_dir, itemids, duckdb_module)
        return self._get_bucket_files_for_ids(bucket_dir, itemids, duckdb_module, selector_column=selector_column)

    def _get_bucket_files_for_ids(
        self, bucket_dir: Path, itemids: Iterable[object], duckdb_module,
        *, selector_column: Optional[str] = None,
    ) -> Tuple[set, int, Tuple[Path, ...]]:
        layout = storage_layout.read_bucket_contract(
            Path(bucket_dir), allow_legacy=self.config.name == "aumc", cache=self._bucket_layout_cache,
        )
        targets, files = layout.select(self, selector_column, itemids)
        storage_layout.record_bucket_consumed(
            self, Path(bucket_dir).name.removesuffix("_bucket"), layout, files
        )
        return targets, layout.modulus, files

    def _get_parquet_columns_for_files(self, files: Iterable[Path]) -> set:
        """Return the union of Parquet schema columns for an explicit file list."""
        file_list = tuple(sorted((Path(file_path) for file_path in files), key=lambda path: str(path)))
        if not file_list:
            return set()

        signature = []
        for file_path in file_list:
            try:
                stat = file_path.stat()
            except OSError:
                return set()
            signature.append((str(file_path.resolve()), stat.st_mtime_ns, stat.st_size))
        cache_key = tuple(signature)

        with self._lock:
            cached = self._parquet_columns_cache.get(cache_key)
        if cached is not None:
            return set(cached)

        try:
            import pyarrow.parquet as pq
        except Exception:
            return set()

        columns = set()
        missing_files = []
        with self._lock:
            for file_path, file_signature in zip(file_list, signature):
                cached_file_columns = self._parquet_file_columns_cache.get(file_signature)
                if cached_file_columns is None:
                    missing_files.append((file_path, file_signature))
                else:
                    columns.update(cached_file_columns)

        for file_path, file_signature in missing_files:
            try:
                file_columns = frozenset(str(name) for name in pq.ParquetFile(file_path).schema_arrow.names)
            except Exception:
                return set()
            columns.update(file_columns)
            with self._lock:
                self._parquet_file_columns_cache[file_signature] = file_columns

        frozen = frozenset(columns)
        with self._lock:
            self._parquet_columns_cache[cache_key] = frozen
        return set(frozen)
    
    def _read_mimic3_csv_fallback(
        self,
        csv_path: Path,
        columns: Optional[Iterable[str]],
        itemid_filter: Optional[Tuple[str, set]],
        patient_ids_filter: Optional[FilterSpec] = None,
        *, table_name: Optional[str] = None,
    ) -> pd.DataFrame:
        """🚀 MIMIC-III chartevents CSV fallback: read directly from CSV.gz with correct VALUE type
        
        When chartevents_bucket directory doesn't exist (due to memory constraints during conversion),
        this method reads directly from the original CSV.gz file using DuckDB with proper type hints.
        
        The key issue is that DuckDB's read_csv_auto incorrectly detects the VALUE column as DOUBLE
        when early rows have numeric values, causing text values like "4 Spontaneously" (GCS scores)
        to become NaN. We use types={'VALUE': 'VARCHAR'} to preserve these text values.
        
        Args:
            csv_path: Path to CHARTEVENTS.csv.gz
            columns: Columns to select (will be uppercased for MIMIC-III)
            itemid_filter: (column_name, set_of_itemids) for filtering
            patient_ids_filter: Optional patient ID filter
            
        Returns:
            DataFrame with the requested data
        """
        if (
            patient_ids_filter is not None
            and patient_ids_filter.op == FilterOp.IN
            and not patient_ids_filter._value_set
        ):
            return pd.DataFrame(columns=list(columns) if columns else [])

        try:
            import duckdb
        except ImportError:
            logger.warning("DuckDB not installed, cannot use MIMIC-III CSV fallback")
            return pd.DataFrame()
        
        logger.info("MIMIC-III CSV fallback mode: reading from %s (keeping VALUE as string)", csv_path.name)
        
        # Build column selection - MIMIC-III uses UPPERCASE column names in CSV
        if columns:
            # Map common column names to MIMIC-III uppercase
            col_mapping = {
                'icustay_id': 'ICUSTAY_ID',
                'subject_id': 'SUBJECT_ID', 
                'hadm_id': 'HADM_ID',
                'charttime': 'CHARTTIME',
                'itemid': 'ITEMID',
                'value': 'VALUE',
                'valuenum': 'VALUENUM',
                'valueuom': 'VALUEUOM',
            }
            upper_cols = []
            for c in columns:
                upper_cols.append(col_mapping.get(c.lower(), c.upper()))
            columns_sql = ", ".join(upper_cols)
        else:
            columns_sql = "*"
        
        # Build WHERE conditions
        where_conditions = []
        table = table_name or csv_path.name.split(".")[0].lower()
        header = list(pd.read_csv(csv_path, nrows=0).columns)
        quality_sql = mimic_chart_quality_sql(self.config.name, table, header, alias='')
        if quality_sql:
            where_conditions.append(quality_sql.removeprefix(' AND '))
        
        # ITEMID filter (critical for performance - filters 330M rows to small subset)
        if itemid_filter:
            filter_col, filter_ids = itemid_filter
            # MIMIC-III uses uppercase ITEMID
            filter_col_upper = filter_col.upper()
            itemids_list = ", ".join(str(int(x)) for x in filter_ids)
            where_conditions.append(f"{filter_col_upper} IN ({itemids_list})")
            logger.debug(f"🎯 CSV filter: {filter_col_upper} IN ({len(filter_ids)} IDs)")
        
        # Patient ID filter
        if patient_ids_filter and patient_ids_filter.value:
            id_col = patient_ids_filter.column.upper()  # MIMIC-III uses uppercase
            values = patient_ids_filter.value
            if isinstance(values, (list, tuple, set)):
                value_list = list(values)
            elif isinstance(values, (str, bytes)):
                value_list = [values]
            elif isinstance(values, pd.Series):
                value_list = values.tolist()
            else:
                value_list = [values]
            
            if value_list:
                escaped_id_col = str(id_col).replace('"', '""')
                if len(value_list) == 1:
                    where_conditions.append(
                        f'"{escaped_id_col}" = {_duckdb_sql_literal(value_list[0])}'
                    )
                else:
                    values_str = ", ".join(_duckdb_sql_literal(v) for v in value_list)
                    where_conditions.append(f'"{escaped_id_col}" IN ({values_str})')
        
        # Build WHERE clause
        where_clause = ""
        if where_conditions:
            where_clause = "WHERE " + " AND ".join(where_conditions)
        
        # Strict parsing with the table's declared schema (delta17c): the
        # header must name the configured columns in order; every column is
        # read with its configured type (VALUE stays text, so GCS strings such
        # as "4 Spontaneously" survive) instead of sniffing; and RFC 4180 is
        # enforced (strict_mode, no null padding). A row that does not parse
        # (extra or missing columns, an unterminated quote, a value that does
        # not cast) is never dropped or shifted: DuckDB stores it as a reject
        # and any reject refuses the read with csv_rows_rejected, its row count
        # and reason classes. Quoted commas and quoted newlines stay legal.
        # DuckDB 1.5 rejects all four classes, so no post-parse line scan is
        # needed; a scan whose reject table was not recorded is refused too.
        columns_spec, timestamp_format = self._mimic3_csv_schema(table, header)
        rejects = f"easyicu_csv_rejects_{uuid.uuid4().hex}"
        options = f"""
                header=true,
                auto_detect=false,
                columns={columns_spec},
                delim=',',
                quote='"',
                escape='"',
                null_padding=false,
                strict_mode=true,
                timestampformat='{timestamp_format}'"""
        query = f"""
            SELECT {columns_sql}
            FROM read_csv(
                '{_duckdb_path(csv_path)}',{options},
                store_rejects=true,
                rejects_scan='{rejects}_scan',
                rejects_table='{rejects}'
            )
            {where_clause}
        """

        try:
            con = _get_duckdb_connection()
            try:
                arrow_table = con.execute(query).fetch_arrow_table()
                df = _arrow_to_pandas_compat(arrow_table, split_blocks=True)
                del arrow_table
                recorded = con.execute(
                    "SELECT count(*) FROM duckdb_tables() WHERE table_name = ?", [rejects]
                ).fetchone()[0]
                rejected = con.execute(
                    f"SELECT error_type, count(DISTINCT line) FROM {rejects} GROUP BY 1 ORDER BY 1"
                ).fetchall() if recorded else None
                rows = con.execute(
                    f"SELECT count(DISTINCT line) FROM {rejects}"
                ).fetchone()[0] if recorded else None
            finally:
                for name in (rejects, f"{rejects}_scan"):
                    con.execute(f"DROP TABLE IF EXISTS {name}")
            if rejected is None:
                raise storage_layout.TableScanError(
                    "csv_rejects_unrecorded", table,
                    f"{csv_path.name}: the strict scan recorded no reject table",
                )
            if rejected:
                classes = ", ".join(f"{kind}={n}" for kind, n in rejected)
                raise storage_layout.TableScanError(
                    "csv_rows_rejected", table,
                    f"{csv_path.name}: strict parsing rejected {rows} rows ({classes})",
                )
            # Declared types bind only on the columns a query reads, so the
            # selection alone would let a bad VALUENUM through when only
            # itemid/value are read (B-D25-CSV-PROJECTION). The rows reach
            # the caller only after the whole file passed a full-schema scan.
            # It runs after the selection so that rows the selection itself
            # rejects are reported with their per-class counts.
            self._validate_mimic3_csv(con, csv_path, table, header, options)

            # Normalize column names to lowercase (MIMIC-III CSV uses uppercase)
            df.columns = [c.lower() for c in df.columns]

            logger.info("CSV fallback succeeded: loaded %d rows", len(df))
            return df

        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as e:
            # The class only: a reader message can quote a raw row.
            raise RuntimeError(
                f"mimic3_chartevents_csv_read_failed: ({type(e).__name__})"
            ) from e

    _CSV_VALIDATED: set = set()
    _CSV_VALIDATED_LOCK = _threading.Lock()

    @classmethod
    def _validate_mimic3_csv(cls, con, csv_path: Path, table: str, header, options: str) -> None:
        """Cast every declared column of the whole file, once per file version (B-D25-CSV-PROJECTION).

        The scan aggregates every column, so the reader parses and casts each
        one on every row: the optimizer cannot prune a column the result
        depends on. It runs without a reject store, so a parse or cast error
        anywhere in the file raises. The refusal is ``csv_rows_rejected``
        with the error class only (a reader message can quote a raw row). A
        file version that passed is not scanned again in this process: the
        memo key is the realpath plus the binding's stat identity (size,
        mtime_ns, ctime_ns, ino, dev). A file racily clean when the scan
        starts is never memoized, however long the scan runs: the flag is
        frozen from the stat taken before the scan (B-D30-RACY-AGE).
        """
        import duckdb

        from .storage_binding import (
            StorageSourceChanged, active_unit, racily_clean, stat_identity,
        )

        before = stat_identity(table, csv_path)
        unit = active_unit()
        was_racy = racily_clean(before) or (
            unit is not None and os.path.realpath(csv_path) in unit.racy
        )
        key = (os.path.realpath(csv_path), *before)
        with cls._CSV_VALIDATED_LOCK:
            if key in cls._CSV_VALIDATED:
                return
        counts = ", ".join('count("' + str(name).replace('"', '""') + '")' for name in header)
        try:
            con.execute(
                f"SELECT count(*), {counts} FROM read_csv('{_duckdb_path(csv_path)}',{options})"
            ).fetchone()
        except (duckdb.ConversionException, duckdb.InvalidInputException) as exc:
            kind = "CAST" if isinstance(exc, duckdb.ConversionException) else "PARSE"
            raise storage_layout.TableScanError(
                "csv_rows_rejected", table,
                f"{csv_path.name}: the full-schema validation scan refused the file ({kind})",
            ) from None
        after = stat_identity(table, csv_path)
        if after != before:
            raise StorageSourceChanged("storage_source_changed", table, str(csv_path))
        if not was_racy and not racily_clean(after):
            with cls._CSV_VALIDATED_LOCK:
                cls._CSV_VALIDATED.add(key)

    _CSV_SPEC_TYPES = {
        "col_integer": "BIGINT",
        "col_double": "DOUBLE",
        "col_character": "VARCHAR",
        "col_datetime": "TIMESTAMP",
    }

    def _mimic3_csv_schema(self, table: str, header) -> Tuple[str, str]:
        """The configured columns and types of a raw MIMIC-III CSV, checked against its header.

        Returns the DuckDB ``columns`` struct literal and the timestamp format.
        A header that does not name the configured columns in order, a column
        spec without a DuckDB type, or more than one timestamp format is a
        typed refusal: the strict reader never guesses a schema.
        """
        configured = list((self.config.get_table(table).columns or {}).values())
        names = [str(c["name"]) for c in configured]
        if [str(h) for h in header] != names:
            raise storage_layout.TableScanError(
                "csv_header_mismatch", table,
                f"header has {len(header)} columns; the configuration declares {len(names)} "
                "in a fixed order",
            )
        types, formats = [], set()
        for column in configured:
            duck = self._CSV_SPEC_TYPES.get(column.get("spec"))
            if duck is None:
                raise storage_layout.TableScanError(
                    "csv_schema_unsupported", table, f"{column['name']}: spec {column.get('spec')!r}",
                )
            if duck == "TIMESTAMP":
                formats.add(column.get("format") or "%Y-%m-%d %H:%M:%S")
            types.append(f"'{column['name']}': '{duck}'")
        if len(formats) > 1:
            raise storage_layout.TableScanError(
                "csv_schema_unsupported", table, f"{len(formats)} timestamp formats",
            )
        return "{" + ", ".join(types) + "}", next(iter(formats), "%Y-%m-%d %H:%M:%S")

    def _resolve_mimic3_csv(self, table_name: str) -> Optional[Path]:
        """Find an original MIMIC-III CSV/CSV.GZ file for a table.
        
        Returns:
            Path to CSV file if found, None otherwise
        """
        if not self.base_path:
            return None
        
        table_upper = table_name.upper()
        table_lower = table_name.lower()
        possible_names = [
            f'{table_upper}.csv.gz',
            f'{table_lower}.csv.gz',
            f'{table_upper}.csv',
            f'{table_lower}.csv',
        ]
        
        for name in possible_names:
            csv_path = self.base_path / name
            if csv_path.exists():
                return csv_path
        
        return None

    def _resolve_mimic3_chartevents_csv(self) -> Optional[Path]:
        """Find MIMIC-III CHARTEVENTS.csv.gz file."""
        return self._resolve_mimic3_csv('chartevents')

    def _read_partitioned_data_duckdb(self, directory: Path, columns: Optional[Iterable[str]], patient_ids_filter: Optional[FilterSpec] = None, itemid_filter_config: Optional[tuple] = None, table_name: Optional[str] = None, wide_table_value_columns: Optional[List[str]] = None, scan_loader: Optional[Path] = None, resolved_files: Optional[Tuple[Path, ...]] = None) -> pd.DataFrame:
        """使用 DuckDB 读取分区数据（高性能版本）
        
        DuckDB 对单患者/小批量患者查询特别高效，比 PyArrow 快 5-6 倍。
        支持两种目录结构：
        - 普通分区: directory/*.parquet
        - 分桶格式: directory/bucket_id=*/*.parquet (AUMC numericitems_bucket)
        
        Args:
            itemid_filter_config: 可选的 (列名, itemid集合) 元组，用于大表预过滤
            table_name: 表名，用于确定预排序键
            wide_table_value_columns: 🚀 宽表value列列表，用于NULL过滤优化
                                      对于vitalperiodic等宽表，传入如['heartrate']
                                      会生成WHERE heartrate IS NOT NULL条件
        """
        if (
            patient_ids_filter is not None
            and patient_ids_filter.op == FilterOp.IN
            and not patient_ids_filter._value_set
        ):
            return pd.DataFrame(columns=list(columns) if columns else [])

        try:
            import duckdb
        except ImportError:
            # DuckDB 未安装，回退到 PyArrow
            return self._read_partitioned_data_optimized(
                directory, columns, patient_ids_filter, itemid_filter_config=itemid_filter_config,
                table_name=table_name, scan_loader=scan_loader,
                resolved_files=resolved_files,
            )
        
        filter_col, filter_ids = itemid_filter_config or (None, None)
        stay_col, stay_ids = _direct_stay_predicate(patient_ids_filter)
        target_files = resolved_files if resolved_files is not None else (
            self.resolve_target_files(
                table_name, filter_col, filter_ids, loader=scan_loader,
                stay_column=stay_col, stay_values=stay_ids,
            )
            if table_name
            else storage_layout.files_for_directory(
                self, directory, filter_col, filter_ids,
                stay_column=stay_col, stay_values=stay_ids,
            )
        )
        if not target_files:
            return storage_layout.empty_frame(directory, columns)
        columns = mimic_disk_columns(self, directory, table_name, columns, files=target_files)
        target_relation = storage_layout.parquet_relation(target_files)

        # Entry clocks are optional in older converted partitions. Inspect the
        # selected relation before SQL projection, so absence never forces a
        # full-table Arrow fallback or fabricates a numeric timestamp column.
        from .scores.urine_output import partitioned_source_columns

        columns = partitioned_source_columns(_get_duckdb_connection(), target_relation, columns, self.config.name, table_name)
        # 列选择
        if columns:
            select_cols = ", ".join(list(columns))
        else:
            select_cols = "*"
        
        # WHERE 子句（支持多个条件）
        where_conditions = []
        
        # 患者 ID 过滤
        if patient_ids_filter and patient_ids_filter.value:
            id_col = patient_ids_filter.column
            values = patient_ids_filter.value
            
            if isinstance(values, (list, tuple, set)):
                value_list = list(values)
            elif isinstance(values, (str, bytes)):
                value_list = [values]
            elif isinstance(values, pd.Series):
                value_list = values.tolist()
            else:
                try:
                    value_list = list(values)
                except TypeError:
                    value_list = [values]
            
            if value_list:
                if len(value_list) == 1:
                    escaped_id_col = str(id_col).replace('"', '""')
                    where_conditions.append(
                        f'"{escaped_id_col}" = {_duckdb_sql_literal(value_list[0])}'
                    )
                else:
                    escaped_id_col = str(id_col).replace('"', '""')
                    values_str = ", ".join(_duckdb_sql_literal(v) for v in value_list)
                    where_conditions.append(f'"{escaped_id_col}" IN ({values_str})')
        
        # 🚀 大表 itemid 预过滤优化
        if itemid_filter_config:
            filter_col, filter_ids = itemid_filter_config
            if not filter_ids:
                return pd.DataFrame(columns=list(columns) if columns else [])
            # 检查是否为字符串类型的 ID（如 eICU nursecharting）
            ordered_filter_ids = sorted(
                filter_ids,
                key=lambda item: (type(item).__name__, str(item)),
            )
            id_str = ", ".join(
                _duckdb_sql_literal(value) for value in ordered_filter_ids
            )
            escaped_filter_col = str(filter_col).replace('"', '""')
            where_conditions.append(f'"{escaped_filter_col}" IN ({id_str})')
            if DEBUG_MODE:
                logger.info("Large-table optimization: filtering %s to %d IDs", filter_col, len(filter_ids))
        
        # 🚀 宽表NULL过滤优化：跳过value列为NULL的行
        # 这对于eICU vitalperiodic等宽表非常重要
        # 例如：加载hr概念时，heartrate为NULL的行没有意义，可以跳过
        # 这将145M行→12M行，大幅减少数据传输和pandas处理开销
        if wide_table_value_columns:
            for val_col in wide_table_value_columns:
                where_conditions.append(f"{val_col} IS NOT NULL")
            if DEBUG_MODE:
                logger.info(f"🚀 Wide-table NULL filter: {wide_table_value_columns} IS NOT NULL")
        
        # 构建 WHERE 子句
        where_clause = ""
        if where_conditions:
            where_clause = "WHERE " + " AND ".join(where_conditions)
        
        # 🔧 DuckDB 预排序优化：针对超大表在查询时直接排序
        # pandas sort_values 在 1.46 亿行上需要 25 秒，而 DuckDB ORDER BY 只需 1.9 秒
        # 宽表 (vitalperiodic, vitalaperiodic) 必须预排序，否则后续 sort_values 非常慢
        order_by_clause = ""
        PRESORT_TABLES = {'vitalperiodic', 'vitalaperiodic'}  # 需要预排序的宽表
        if table_name and table_name.lower() in PRESORT_TABLES:
            # 获取表配置以确定排序键
            try:
                table_cfg = self.config.get_table(table_name)
                sort_keys = []
                
                # 获取 ID 列
                if table_cfg.defaults.id_var:
                    sort_keys.append(table_cfg.defaults.id_var)
                else:
                    icustay_cfg = self.config.id_configs.get('icustay')
                    if icustay_cfg:
                        sort_keys.append(icustay_cfg.id)
                
                # 获取时间列
                if table_cfg.defaults.index_var:
                    sort_keys.append(table_cfg.defaults.index_var)
                
                if sort_keys:
                    for _key in sort_keys:
                        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(_key)):
                            raise ValueError(
                                f"Refusing to ORDER BY non-identifier column {_key!r} "
                                f"for table {table_name!r}"
                            )
                    _quoted = [f'"{str(_key).replace(chr(34), chr(34)*2)}"' for _key in sort_keys]
                    order_by_clause = f" ORDER BY {', '.join(_quoted)}"
                    logger.debug(f"🚀 Wide-table pre-sort: {table_name} ORDER BY {sort_keys}")
            except ValueError:
                raise
            except Exception as e:
                logger.debug(f"Cannot get the table configuration for pre-sorting: {e}")
        
        query = f"SELECT {select_cols} FROM {target_relation} {where_clause}{order_by_clause}"

        try:
            con = _get_duckdb_connection()
            try:
                arrow_table = con.execute(query).fetch_arrow_table()
                df = _arrow_to_pandas_compat(arrow_table, split_blocks=True)
                del arrow_table
            except Exception:
                df = con.execute(query).fetchdf()
            return df
        except storage_layout.StorageIntegrityError:
            raise
        except Exception as e:
            logger.warning(f"DuckDB read failed; falling back to PyArrow: {e}")
            return self._read_partitioned_data_optimized(
                directory, columns, patient_ids_filter, itemid_filter_config=itemid_filter_config,
                table_name=table_name, scan_loader=scan_loader,
                resolved_files=target_files,
            )
    
    def _read_partitioned_data_optimized(self, directory: Path, columns: Optional[Iterable[str]], patient_ids_filter: Optional[FilterSpec] = None, itemid_filter_config: Optional[tuple] = None, table_name: Optional[str] = None, scan_loader: Optional[Path] = None, resolved_files: Optional[Tuple[Path, ...]] = None) -> pd.DataFrame:
        """读取分区数据（优化版本）
        
        Args:
            itemid_filter_config: 可选的 (列名, itemid集合) 元组，用于大表预过滤
        """
        if (
            patient_ids_filter is not None
            and patient_ids_filter.op == FilterOp.IN
            and not patient_ids_filter._value_set
        ):
            return pd.DataFrame(columns=list(columns) if columns else [])

        filter_col, filter_values = itemid_filter_config or (None, None)
        stay_col, stay_ids = _direct_stay_predicate(patient_ids_filter)
        if resolved_files is None:
            # A supplied set was already validated and recorded by the caller.
            if table_name and scan_loader is not None:
                resolved_files = self.resolve_target_files(
                    table_name, filter_col, filter_values, loader=scan_loader,
                    stay_column=stay_col, stay_values=stay_ids,
                )
            else:
                resolved_files = storage_layout.files_for_directory(
                    self, directory, filter_col, filter_values,
                    stay_column=stay_col, stay_values=stay_ids,
                )
        if not resolved_files:
            return storage_layout.empty_frame(directory, columns)
        columns = mimic_disk_columns(self, directory, table_name, columns, files=resolved_files)
        try:
            import pyarrow.dataset as ds
            
            # 🚀 使用PyArrow Dataset - 最快的方式
            # Every resolved file is read: a corrupt or unreadable shard fails
            # the scan and the per-file read below names it with a typed
            # refusal (table_scan_file_unreadable). It is never excluded.
            dataset = ds.dataset(
                [str(p) for p in resolved_files],
                format='parquet',
                partitioning=None,
                exclude_invalid_files=False,
            )
            schema_names = list(dataset.schema.names)
            schema_by_lower = {
                str(name).lower(): str(name) for name in schema_names
            }
            requested_columns = list(columns) if columns else None
            actual_columns = None
            actual_to_requested = {}
            if requested_columns is not None:
                actual_columns = []
                for requested in requested_columns:
                    actual = schema_by_lower.get(str(requested).lower())
                    if actual is None:
                        continue
                    if actual not in actual_columns:
                        actual_columns.append(actual)
                    actual_to_requested[actual] = str(requested)
            
            # 构建过滤表达式（支持多个条件）
            filter_exprs = []
            
            # 患者 ID 过滤
            if patient_ids_filter:
                id_col = schema_by_lower.get(
                    str(patient_ids_filter.column).lower()
                )
                values = patient_ids_filter.value
                if isinstance(values, (list, tuple, set)):
                    value_list = list(values)
                elif isinstance(values, pd.Series):
                    value_list = values.tolist()
                else:
                    try:
                        value_list = list(values)
                    except TypeError:
                        value_list = [values]

                if not value_list:
                    wanted_cols = requested_columns or schema_names
                    return pd.DataFrame(columns=wanted_cols)
                if id_col is None:
                    logger.warning(
                        "Partitioned read cannot apply patient filter: "
                        "column %s is absent from %s",
                        patient_ids_filter.column,
                        directory,
                    )
                    return pd.DataFrame(columns=requested_columns or schema_names)

                try:
                    filter_exprs.append(ds.field(id_col).isin(value_list))
                except Exception:
                    pass
            
            # 🚀 大表优化：itemid 预过滤 (AUMC numericitems, MIIV chartevents/labevents)
            if itemid_filter_config:
                try:
                    filter_col, filter_ids = itemid_filter_config
                    actual_filter_col = schema_by_lower.get(
                        str(filter_col).lower()
                    )
                    if actual_filter_col is None:
                        return pd.DataFrame(
                            columns=requested_columns or schema_names
                        )
                    filter_exprs.append(
                        ds.field(actual_filter_col).isin(list(filter_ids))
                    )
                    if DEBUG_MODE:
                        logger.info("Large-table optimization (PyArrow): filtering %s to %d IDs", actual_filter_col, len(filter_ids))
                except Exception:
                    pass
            
            # 合并过滤条件
            filter_expr = None
            if filter_exprs:
                filter_expr = filter_exprs[0]
                for expr in filter_exprs[1:]:
                    filter_expr = filter_expr & expr

            if actual_columns is not None and storage_layout.ORDINAL in schema_names:
                actual_columns.append(storage_layout.ORDINAL)
            # 批量读取，启用受控的 PyArrow 全局 CPU 线程池。
            #
            # Dataset.to_table(use_threads=...) 接受的是 bool，不是线程数。旧代码
            # 把整数 ``thread_count`` 直接传进去；任何正整数都会变成 True，因此
            # 在 384 核服务器上实际放开了整个 Arrow CPU 池，而不是预期的 8 个
            # 线程。这会在大分区扫描时造成明显的短时内存尖峰。先显式限制全局
            # Arrow CPU 池，再用 bool 控制本次扫描，才能让
            # EASYICU_ARROW_THREADS 在 Windows/macOS/Linux 上真正生效。
            import os as _os
            import pyarrow as _pa
            from easyicu.runtime.parallel_config import get_global_config

            _env_at = _os.environ.get('EASYICU_ARROW_THREADS')
            if _env_at:
                try:
                    thread_count = max(1, int(_env_at))
                except ValueError:
                    logger.warning(
                        "Ignoring invalid EASYICU_ARROW_THREADS=%r",
                        _env_at,
                    )
                    thread_count = min(
                        (_os.cpu_count() or 4),
                        8,
                        get_global_config().max_workers,
                    )
            else:
                thread_count = min(
                    (_os.cpu_count() or 4),
                    8,
                    get_global_config().max_workers,
                )

            if _pa.cpu_count() != thread_count:
                _pa.set_cpu_count(thread_count)
            use_arrow_threads = thread_count > 1

            if requested_columns is not None:
                table = dataset.to_table(
                    columns=actual_columns,
                    filter=filter_expr,
                    use_threads=use_arrow_threads,
                )
            else:
                table = dataset.to_table(
                    filter=filter_expr,
                    use_threads=use_arrow_threads,
                )

            # 转换为 pandas，使用 zero-copy 优化
            frame = _arrow_to_pandas_compat(table, split_blocks=True)
            frame = storage_layout.restore_frame_order(frame)
            if requested_columns is not None:
                frame = frame.rename(columns=actual_to_requested)
                frame = frame.reindex(columns=requested_columns)
            return frame
            
        except TYPED_VALUE_FAILURES:
            raise
        except Exception:
            # 回退到简单方式
            try:
                parquet_files = resolved_files
                
                if not parquet_files:
                    return pd.DataFrame(columns=list(columns) if columns else [])
                
                # 准备过滤条件
                filter_ids = None
                id_column = None
                if patient_ids_filter:
                    id_column = patient_ids_filter.column
                    if isinstance(patient_ids_filter.value, (list, tuple, set)):
                        filter_ids = set(patient_ids_filter.value)
                    else:
                        filter_ids = {patient_ids_filter.value}
                
                # 快速读取+过滤
                chunks = []
                unreadable = storage_layout.unreadable_file_errors()
                for file_path in parquet_files:
                    try:
                        if columns:
                            wanted = list(columns)
                            if storage_layout.ORDINAL in storage_layout.parquet_columns(file_path):
                                wanted.append(storage_layout.ORDINAL)
                            df_chunk = pd.read_parquet(file_path, columns=wanted)
                        else:
                            df_chunk = pd.read_parquet(file_path)
                    except unreadable as exc:
                        raise storage_layout.unreadable_file(
                            table_name or directory.name, file_path, exc
                        ) from exc
                    
                    # 立即应用过滤（减少内存占用）
                    if filter_ids and id_column and id_column in df_chunk.columns:
                        df_chunk = df_chunk[df_chunk[id_column].isin(filter_ids)]
                    
                    if itemid_filter_config:
                        df_chunk = df_chunk[df_chunk[filter_col].isin(filter_values)]
                    # 只保留有数据的chunk
                    if len(df_chunk) > 0:
                        chunks.append(df_chunk)
                
                # 合并所有chunks
                if chunks:
                    return storage_layout.restore_frame_order(pd.concat(chunks, ignore_index=True))
                else:
                    # 返回空DataFrame，保持列结构
                    if columns:
                        return pd.DataFrame(columns=list(columns))
                    else:
                        return pd.DataFrame()
            
            except TYPED_VALUE_FAILURES:
                raise  # a typed failure keeps its type (D10D)
            except Exception as e:
                # Both the dataset scan and the per-file read failed on the
                # resolved files.  The legacy fallback globs only top-level
                # files, so a bucketed table would come back silently empty.
                raise RuntimeError(
                    f"partitioned_read_failed: {directory.name} ({type(e).__name__}: {e})"
                ) from e
    
    def _read_partitioned_data_fallback(self, directory: Path, columns: Optional[Iterable[str]], patient_ids_filter: Optional[FilterSpec] = None, *, table_name: str) -> pd.DataFrame:
        """Read a table's partitioned data through the storage policy's validated set."""
        
        # 🔍 调试日志：显示分区加载请求的列
        if DEBUG_MODE and columns:
            logger.debug(f"Partitioned table {directory.name} requested columns: {list(columns)}")
        
        files = list(self.resolve_target_files(table_name, loader=directory))
        if not files:
            # 没有找到 parquet 文件
            return pd.DataFrame()
        
        num_files = len(files)
        
        # 准备患者ID过滤器 (支持多种数据库的ID列)
        filter_tuple = None
        if patient_ids_filter and patient_ids_filter.column in ['subject_id', 'hadm_id', 'icustay_id', 'stay_id', 'admissionid', 'patientid']:
            target_ids = set(patient_ids_filter.value) if not isinstance(patient_ids_filter.value, str) else {patient_ids_filter.value}
            filter_tuple = (patient_ids_filter.column, target_ids)
            if DEBUG_MODE: print(f"   📁 加载 {directory.name} ({num_files} 个 parquet 分区) - 过滤 {len(target_ids)} 个患者...")
        else:
            if DEBUG_MODE: print(f"   📁 加载 {directory.name} ({num_files} 个 parquet 分区)...")
        
        # 修复：传递具体的parquet文件列表，而不是目录，避免混合格式问题
        dataset_df = self._read_parquet_dataset(
            directory,
            files,  # 传递具体的parquet文件列表
            columns=list(columns) if columns else None,
            filter_spec=patient_ids_filter,
        )
        if dataset_df is not None:
            return dataset_df
        # Fallback: iterate individual parquet files
        dfs = []
        arrow_filters = None
        if patient_ids_filter:
            arrow_filters = self._build_dataset_filter(patient_ids_filter)
        for f in files:
            if arrow_filters is not None or columns is not None:
                try:
                    import pyarrow.parquet as pq  # type: ignore
                    table = pq.read_table(
                        f,
                        columns=list(columns) if columns else None,
                    )
                    if arrow_filters is not None:
                        table = table.filter(arrow_filters)
                    df = _arrow_to_pandas_compat(table)
                    dfs.append(df)
                    continue
                except Exception:
                    pass  # Fallback to pandas.read_parquet below
            df = _coerce_string_dtypes(pd.read_parquet(f, columns=list(columns) if columns else None))
            # NOTE: This fallback path is rare; primary path uses _arrow_to_pandas_compat above
            if filter_tuple:
                col_name, target_ids = filter_tuple
                if col_name in df.columns:
                    df = df[df[col_name].isin(target_ids)]
            dfs.append(df)
        
        # 合并所有分区
        if dfs:
            return pd.concat(dfs, ignore_index=True)
        
        # 没有找到任何parquet文件
        return pd.DataFrame()

    def _read_parquet_dataset(
        self,
        directory: Path,
        files: Optional[List[Path]] = None,
        columns: Optional[Sequence[str]] = None,
        filter_spec: Optional[FilterSpec] = None,
    ) -> Optional[pd.DataFrame]:
        """Attempt to read a parquet directory via PyArrow Dataset for fast filtering."""
        try:
            import pyarrow.dataset as ds  # type: ignore
        except ImportError:
            return None

        filter_expr = None
        if filter_spec is not None:
            filter_expr = self._build_dataset_filter(filter_spec)
        try:
            # 修复：使用传入的文件列表创建dataset，避免混合格式问题
            if files is not None:
                # 使用具体的parquet文件列表
                dataset = ds.dataset(files, format="parquet")
            else:
                # 回退到原始逻辑（仅包含parquet文件的目录）
                try:
                    dataset = ds.dataset(directory, format="parquet", partitioning="hive")
                except (ValueError, TypeError):
                    dataset = ds.dataset(directory, format="parquet")

            table = dataset.to_table(columns=columns, filter=filter_expr)
            return _arrow_to_pandas_compat(table)
        except (OSError, ValueError, TypeError) as exc:
            if DEBUG_MODE:
                logger.debug("PyArrow dataset read failed for %s: %s", directory, exc)
            return None

    @staticmethod
    def _build_dataset_filter(filter_spec: FilterSpec):
        """Convert FilterSpec to a PyArrow Dataset expression."""
        try:
            import pyarrow.dataset as ds  # type: ignore
        except ImportError:
            return None

        field = ds.field(filter_spec.column)
        if filter_spec.op == FilterOp.EQ:
            return field == filter_spec.value
        if filter_spec.op == FilterOp.IN:
            values = _ensure_sequence(filter_spec.value)
            return field.isin(values)
        if filter_spec.op == FilterOp.BETWEEN:
            lower, upper = filter_spec.value
            return (field >= lower) & (field <= upper)
        return None

    def _read_dataset(
        self,
        table_name: str,
        dataset_cfg: DatasetOptions,
        columns: Optional[Iterable[str]],
        patient_ids_filter: Optional[FilterSpec],
    ) -> pd.DataFrame:
        """Read a table via explicit PyArrow Dataset configuration."""
        try:
            import pyarrow.dataset as ds  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "PyArrow is required for dataset-backed tables. "
                "Install pyarrow or remove the dataset configuration."
            ) from exc

        root = dataset_cfg.path or table_name
        root_path = Path(root)
        if not root_path.is_absolute():
            if self.base_path is None:
                raise ValueError(
                    f"Dataset path '{root}' for table '{table_name}' is relative, "
                    "but data source has no base_path."
                )
            root_path = self.base_path / root_path

        partitioning = dataset_cfg.partitioning or "hive"
        format_name = dataset_cfg.format or "parquet"
        options = dataset_cfg.options or {}

        try:
            dataset = ds.dataset(
                root_path,
                format=format_name,
                partitioning=partitioning,
                **options,
            )
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"Failed to initialise dataset for table '{table_name}' at {root_path}: {exc}"
            ) from exc

        # Native MIMIC-III headers are uppercase; Arrow projection and filters
        # are case-sensitive, unlike the DuckDB path.
        if self.config.name in {'mimic', 'mimic_demo'}:
            by_lower = {c.lower(): c for c in dataset.schema.names}
            if columns is not None:
                columns = [by_lower.get(c.lower(), c) for c in columns]
            if patient_ids_filter is not None:
                patient_ids_filter = replace(
                    patient_ids_filter,
                    column=by_lower.get(patient_ids_filter.column.lower(), patient_ids_filter.column),
                )
        filter_expr = self._build_dataset_filter(patient_ids_filter) if patient_ids_filter else None
        logger.info("📁 Using PyArrow dataset for %s (%s)", table_name, root_path)

        columns = mimic_source_columns(self.config.name, table_name, columns, dataset.schema.names)
        requested_columns = list(columns) if columns is not None else None
        effective_columns: Optional[List[str]] = None
        missing_columns: List[str] = []
        if requested_columns:
            available = set(dataset.schema.names)
            missing_columns = [col for col in requested_columns if col not in available]
            effective_columns = [col for col in requested_columns if col in available]
            if not effective_columns:
                effective_columns = None

        table = dataset.to_table(columns=effective_columns, filter=filter_expr)
        frame = _arrow_to_pandas_compat(table)

        if requested_columns:
            frame = frame.reindex(columns=requested_columns)
        if missing_columns:
            logger.warning(
                "Dataset %s missing columns %s; filled with NA values", table_name, ", ".join(missing_columns)
            )
        return frame
    

def load_table(
    data_source: ICUDataSource,
    table_name: str,
    *,
    columns: Optional[Iterable[str]] = None,
    filters: Optional[Iterable[FilterSpec]] = None,
) -> ICUTable:
    """Functional façade delegating to :meth:`ICUDataSource.load_table`."""

    return data_source.load_table(table_name, columns=columns, filters=filters)

def _ensure_sequence(value: Any) -> List[Any]:
    """Normalise scalars/iterables for filter construction."""
    if value is None:
        return []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    try:
        # 🔧 FIX: 字符串不应该被转换为字符列表
        if isinstance(value, (str, bytes)):
            return [value]
        return list(value)
    except TypeError:
        return [value]

def _coerce_datetime(series: pd.Series) -> pd.Series:
    """Coerce a Series to datetime type, handling various edge cases.
    
    ⚡ 性能优化: 减少重复的类型检查和转换
    """
    # ⚡ 快速路径1: 已经是datetime且无时区
    if pd.api.types.is_datetime64_any_dtype(series):
        if hasattr(series.dt, 'tz') and series.dt.tz is not None:
            return series.dt.tz_localize(None)
        return series
    
    # ⚡ 快速路径2: 数值型不转换
    if pd.api.types.is_numeric_dtype(series):
        return series
    
    # ⚡ 优化: 一次性检查和reset index
    has_dup_idx = series.index.duplicated().any()
    if has_dup_idx:
        series = series.reset_index(drop=True)
    
    # ⚡ 优化: 统一使用coerce模式，避免try-except开销
    try:
        converted = pd.to_datetime(series, errors="coerce", utc=True)
        # 只在转换成功时移除时区
        if converted is not None and hasattr(converted, 'dt'):
            return converted.dt.tz_localize(None)
        return series
    except Exception:
        # 极端情况：返回原值
        return series


def _mark_icu_relative_charttime(df: pd.DataFrame) -> None:
    """Declare that ``charttime`` already holds ICU-relative hours.

    The SICdb SQL computes ``(Offset - ICUOffset) / 3600`` itself; the concept
    layer must not treat that column as raw seconds again.
    """
    if "charttime" in df.columns:
        df.attrs["easyicu_time_columns"] = {
            **df.attrs.get("easyicu_time_columns", {}),
            "charttime": "icu_relative_hours",
        }


def load_bucketed_table_aggregated(
    data_source: "ICUDataSource",
    table_name: str,
    value_column: str,
    itemids: List[int],
    interval_minutes: float = 60.0,
    patient_ids: Optional[List] = None,
    agg_func: str = 'median',  # 'median', 'mean', 'max', 'min', 'first', 'sum'
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    value_min: Optional[float] = None,
    value_max: Optional[float] = None,
    include_unit: bool = False,  # 🚀 包含unit列（供convert_unit callback使用）
    convert_unit_op: Optional[str] = None,  # 🚀 DuckDB内联convert_unit运算符
    convert_unit_factor: Optional[float] = None,  # 🚀 DuckDB内联convert_unit因子
    convert_unit_filter: Optional[str] = None,  # 🚀 DuckDB内联convert_unit单位过滤模式
    value_transform: Optional[str] = None,  # 🚀 通用SQL值转换表达式（如 percent_as_numeric, set_val_na）
    itemid_col: Optional[str] = None,
    retain_source_time: bool = False,
    icu_window: Optional["IcuEpisodeWindow"] = None,
    source_bounds_concept: Optional[str] = None,
) -> pd.DataFrame:
    """
    🚀 高性能分桶表加载：在DuckDB中完成聚合降采样

    ``icu_window`` (from ``ConceptResolver._icu_episode_window``) keeps only
    rows whose raw ICU-relative hour lies in the episode, before the hour
    floor, exactly as the pandas path clips before ``change_interval``.

    针对AUMC numericitems、HiRID observations等分桶表优化。
    直接在DuckDB中完成小时聚合，避免加载3700万行到Python再降采样。

    关键优化：
    - 只扫描目标桶（而非全部100个桶）
    - 在DuckDB中完成时间聚合（37M → 2.5M行）
    - 显著降低内存使用（<500MB vs 5GB+）

    Args:
        data_source: ICU数据源
        table_name: 原始表名（如'numericitems'），会自动查找对应的分桶目录
        value_column: 值列名（如'value'）
        itemids: 要提取的itemid列表
        interval_minutes: 时间聚合间隔（分钟），默认60分钟
        patient_ids: 可选的患者ID过滤
        agg_func: 聚合函数，默认'median'（与R ricu一致）
        id_col: ID列名（可选，默认根据数据库推断）
        time_col: 时间列名（可选，默认根据数据库推断）

    Returns:
        聚合后的DataFrame
    """
    import duckdb
    
    # 确定数据库类型
    if patient_ids is not None and len(patient_ids) == 0:
        return pd.DataFrame()
    db_name = data_source.config.name if hasattr(data_source.config, 'name') else 'unknown'
    
    base_path = data_source.base_path
    if not data_source.resolve_target_files(table_name, consume=False):  # existence probe
        raise ValueError(f"Cannot find parquet source for {table_name}")

    table_cfg = None
    try:
        table_cfg = data_source.config.get_table(table_name)
    except Exception:
        table_cfg = None

    # Prefer the registered table key. This keeps community profiles with
    # native string encounter identifiers out of legacy stay_id assumptions.
    if id_col is None:
        configured_id_col = getattr(
            getattr(table_cfg, "defaults", None), "id_var", None
        )
        if db_name in {"zhejiang_eicu", "jinhua", "zigong"} and configured_id_col:
            id_col = configured_id_col
        elif db_name == 'aumc':
            id_col = 'admissionid'
        elif db_name == 'hirid':
            id_col = 'patientid'
        elif db_name in ('mimic', 'mimic_demo'):
            id_col = 'icustay_id'
        elif db_name in ('sic', 'sic_demo'):
            id_col = 'CaseID'
        elif db_name in ('eicu', 'eicu_demo'):
            id_col = 'patientunitstayid'
        else:
            id_col = 'stay_id'
    
    if time_col is None:
        configured_time_col = getattr(
            getattr(table_cfg, "defaults", None), "index_var", None
        )
        if db_name in {"zhejiang_eicu", "jinhua", "zigong"} and configured_time_col:
            time_col = configured_time_col
        elif db_name == 'aumc':
            # AUMC: most tables use 'measuredat', but drugitems uses 'start'
            if table_name == 'drugitems':
                time_col = 'start'
            else:
                time_col = 'measuredat'  # AUMC使用measuredat（毫秒时间戳）
        elif db_name == 'hirid':
            time_col = 'datetime'
        elif db_name in ('sic', 'sic_demo'):
            time_col = 'Offset'
        elif db_name in ('eicu', 'eicu_demo'):
            configured_time_col = getattr(getattr(table_cfg, 'defaults', None), 'index_var', None)
            time_col = configured_time_col or 'labresultoffset'
        else:
            # MIIV/MIMIC: most tables use 'charttime', but inputevents/procedureevents use 'starttime'
            _starttime_tables = {'inputevents', 'inputevents_mv', 'inputevents_cv', 'procedureevents'}
            if table_name in _starttime_tables:
                time_col = 'starttime'
            else:
                time_col = 'charttime'
    
    # 确定itemid列名。概念源显式传入的 sub_var 优先于表默认值：
    # eICU intakeoutput 的常规液体概念使用 celllabel，官方尿量表型使用
    # 更严格的 cellpath。
    if itemid_col is not None:
        itemid_col = str(itemid_col)
    elif db_name == 'aumc':
        itemid_col = 'itemid'
    elif db_name == 'hirid':
        itemid_col = 'variableid'
    elif db_name in ('sic', 'sic_demo'):
        # SIC tables: data_float_h uses DataID, laboratory uses LaboratoryID
        # Caller should pass the correct column via source.sub_var
        itemid_col = 'DataID' if table_name in ('data_float_h',) else 'LaboratoryID'
    elif db_name in ('eicu', 'eicu_demo'):
        configured_sub_var = getattr(getattr(table_cfg, 'defaults', None), 'sub_var', None)
        if configured_sub_var:
            itemid_col = configured_sub_var
        elif table_name == 'nursecharting':
            itemid_col = 'nursingchartcelltypevalname'
        elif table_name == 'intakeoutput':
            # 2026-05-19 fix: intakeoutput's defaults block in
            # data-sources.json has no `sub_var`, but the concept-dict
            # consistently passes `sub_var: celllabel`. Without this
            # explicit fall-back the DuckDB query referenced `labname`
            # and broke all eicu fluid-balance / total_input_ml extractions.
            itemid_col = 'celllabel'
        elif table_name in ('infusiondrug', 'medication'):
            itemid_col = 'drugname'
        elif table_name == 'treatment':
            itemid_col = 'treatmentstring'
        elif table_name == 'respiratorycare':
            itemid_col = 'respchartvaluelabel'
        else:
            itemid_col = 'labname'
    else:
        itemid_col = 'itemid'
    
    # 计算目标桶
    conn = _get_duckdb_connection()
    from .utils.icu_window import IcuWindowSql

    _window_sql = IcuWindowSql(conn, icu_window)
    
    target_files = data_source.resolve_target_files(table_name, itemid_col, itemids)
    if not target_files:
        return pd.DataFrame()
    glob_pattern = "[" + ", ".join(_duckdb_sql_literal(_duckdb_path(f)) for f in target_files) + "]"
    target_relation = storage_layout.parquet_relation(target_files)

    raw_columns = data_source._get_parquet_columns_for_files(target_files)
    if not raw_columns:
        try:
            import pyarrow.parquet as pq

            if all(pq.read_metadata(path).num_columns == 0 for path in target_files):
                storage_layout.record_table_unavailable(data_source, table_name)
                return pd.DataFrame()
            raw_columns = {
                col[0]
                for col in conn.execute(
                    f"SELECT * FROM {target_relation} LIMIT 0"
                ).description
            }
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            raise RuntimeError(
                f"Could not inspect Parquet schema for {table_name!r}"
            ) from exc

    # 🔧 FIX 2026-05-11: case-insensitive 列存在性检查（同 multi-concept 路径，应对 MIMIC-III 1.4 大写列名）
    raw_columns_by_lower = {str(c).lower(): str(c) for c in raw_columns}
    raw_columns_lower = set(raw_columns_by_lower)

    # 🔧 FIX 2026-05-16: detect VARCHAR-typed numeric value columns (e.g. eicu
    # respiratorycharting.respchartvalue) and rewrite SQL references to use
    # TRY_CAST(... AS DOUBLE). Without this, WHERE bounds and MEDIAN() fail with
    # "Cannot compare values of type VARCHAR and type DECIMAL".
    _value_col_is_string = False
    try:
        _types = conn.execute(
            f"DESCRIBE SELECT {value_column} FROM {target_relation} LIMIT 0"
        ).fetchall()
        if _types:
            _t = str(_types[0][1]).upper()
            _value_col_is_string = _t.startswith("VARCHAR") or _t == "STRING" or _t.startswith("TEXT")
    except Exception:
        _value_col_is_string = False
    if _value_col_is_string:
        _value_col_numeric = f"TRY_CAST({value_column} AS DOUBLE)"
    else:
        _value_col_numeric = value_column

    patient_filter_col = id_col
    patient_filter_values = patient_ids
    join_left_col = id_col
    output_id_col = id_col

    hospital_tables = {'prescriptions', 'labevents', 'microbiologyevents', 'emar', 'pharmacy', 'services'}
    if (
        db_name in ('miiv', 'miiv_demo', 'mimic', 'mimic_demo', 'nwicu')
        and table_name in hospital_tables
        and id_col not in raw_columns_lower
        and 'hadm_id' in raw_columns_lower
    ):
        stay_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
        source_id_col = 'icustay_id' if db_name in ('mimic', 'mimic_demo') else 'stay_id'
        join_left_col = 'hadm_id'
        output_id_col = stay_col
        if patient_ids:
            try:
                icustays_tbl = data_source.load_table(
                    'icustays',
                    columns=[source_id_col, 'hadm_id', 'intime'],
                    filters=[FilterSpec(column=source_id_col, op=FilterOp.IN, value=patient_ids)],
                    verbose=False,
                )
                icustays_df = icustays_tbl.dataframe()
                mapped_hadm_ids = icustays_df['hadm_id'].dropna().unique().tolist() if 'hadm_id' in icustays_df.columns else []
                if mapped_hadm_ids:
                    patient_filter_col = 'hadm_id'
                    patient_filter_values = mapped_hadm_ids
            except storage_layout.StorageIntegrityError:
                raise
            except Exception:
                pass

    # A direct filter on the table's own stay column may narrow a variable ×
    # stay layout to the batch's stay buckets (the WHERE below still applies).
    if patient_filter_values and patient_filter_col == id_col and join_left_col == id_col:
        target_files, glob_pattern, target_relation = _narrow_to_stays(
            data_source, table_name, itemid_col, itemids, target_files,
            id_col, patient_filter_values,
        )

    # 构建WHERE条件
    _has_inline_convert = (
        convert_unit_op is not None and convert_unit_factor is not None
    )
    where_conditions = []
    
    # itemid过滤 (handle both numeric and string itemids)
    _is_string_ids = any(isinstance(x, str) for x in itemids)
    if _is_string_ids:
        ids_str = ", ".join(_duckdb_sql_literal(x) for x in itemids)
    else:
        ids_str = ", ".join(str(x) for x in itemids)
    where_conditions.append(f"{itemid_col} IN ({ids_str})")
    where_conditions.append(f"{value_column} IS NOT NULL")
    
    # 患者过滤
    if patient_filter_values:
        patient_str = ", ".join(
            _duckdb_sql_literal(x) for x in patient_filter_values
        )
        where_conditions.append(f"{patient_filter_col} IN ({patient_str})")
    
    # 🔧 FIX 2026-02: 在DuckDB层过滤原始值范围（匹配R ricu的行为）
    # R ricu: clamp_var() 先将超范围值设为NA → 再按小时聚合（NA不参与median）
    # EasyICU: 必须在聚合前过滤，否则per-itemid-per-hour的median可能超范围
    # 导致某些小时全部被丢弃（即使该小时有其他itemid的合法值）
    # 🚀 当 value_transform 或 inline convert_unit 存在时，min/max 不在 WHERE 过滤 raw column
    # - value_transform (fahr_to_cels/percent_as_numeric): raw column 可能是 VARCHAR 或不同单位
    # - _has_inline_convert (binary_op(*, factor)): raw 值单位与 min/max 不同（如 µmol/L vs mg/dL）
    # 对这些路径不能在 WHERE 中按 raw column 过滤；下方会先转换每个原始值，
    # 再用 CASE 应用 bounds 后聚合，并保留 raw/bounded counts 供 source_bounds 记录。
    
    where_clause = "WHERE " + " AND ".join(where_conditions)
    
    # 聚合函数映射
    agg_map = {
        'median': 'MEDIAN',
        'mean': 'AVG',
        'max': 'MAX',
        'min': 'MIN',
        'first': 'FIRST',
        'sum': 'SUM',
    }
    duckdb_agg = agg_map.get(agg_func, 'MEDIAN')
    
    # 构建时间聚合表达式
    # AUMC: measuredat是毫秒时间戳，需要转换后再聚合
    # 🚀 DuckDB内联convert_unit：在聚合前转换单位值
    # 当 convert_unit_op/factor 有效时，用 CASE WHEN 在聚合前转换值
    # 并且不按 itemid 分组（R ricu 行为：跨 itemid 取 median）
    _raw_count_col = "__easyicu_raw_transformed_non_null"
    _bounded_count_col = "__easyicu_bounded_transformed_non_null"
    _needs_bounds_diagnostics = bool(
        value_min is not None or value_max is not None
    )

    def _bounded_value(expr: str) -> str:
        """Return the transformed value with declared bounds applied per row."""
        conditions = []
        if value_min is not None:
            conditions.append(f"({expr}) >= {value_min}")
        if value_max is not None:
            conditions.append(f"({expr}) <= {value_max}")
        if conditions:
            return f"CASE WHEN {' AND '.join(conditions)} THEN ({expr}) END"
        return expr

    # SQL SUM/AVG depend on DuckDB's thread and partition order. Sum and mean
    # return the group's terms instead; ``exact_terms_to_values`` collapses them
    # with the same order-independent sum as the pandas path.
    _exact_terms = duckdb_agg in ("SUM", "AVG")

    def _sql_aggregate(expr: str) -> str:
        if _exact_terms:
            return f"LIST({expr}) FILTER (WHERE ({expr}) IS NOT NULL)"
        return f"{duckdb_agg}({expr})"

    # Source values that do not convert to a number are counted in the same
    # query: the column's non-null originals minus its converted values
    # (B-IMPLICIT-GATE). Only while a counting scope is active (extraction).
    from .source_bounds import scope_active as _coercion_scope_active

    _coerce_values_col = "__easyicu_coerce_values"
    _coerce_bad_col = "__easyicu_coerce_non_numeric"
    # A numeric source column converts nothing; a VARCHAR one is cast per row.
    _count_coercion = _coercion_scope_active() and _value_col_is_string

    def _raw_value_ref(expr: str) -> Optional[str]:
        match = re.search(
            r'(?:\b[A-Za-z_][A-Za-z0-9_]*\.)?"?\b' + re.escape(str(value_column)) + r'\b"?', expr
        )
        return match.group(0) if match else None

    def _aggregate_select(expr: str):
        """Build bounded aggregation plus raw-value diagnostics."""
        bounded_expr = _bounded_value(expr)
        bounded_agg = _sql_aggregate(bounded_expr)
        unbounded_agg = _sql_aggregate(expr)
        select = f"{bounded_agg} as {value_column}"
        if _needs_bounds_diagnostics:
            select += (
                f", COUNT({expr}) as {_raw_count_col}"
                f", COUNT({bounded_expr}) as {_bounded_count_col}"
            )
        raw_ref = _raw_value_ref(expr) if _count_coercion else None
        if raw_ref is not None:
            # Not a number: present, does not cast, and no declared transform
            # (percent, unit) turned it into one. A transform that sets a
            # numeric value to NA on purpose is not counted.
            select += (
                f", COUNT({raw_ref}) as {_coerce_values_col}"
                f", COUNT(CASE WHEN {raw_ref} IS NOT NULL"
                f" AND TRY_CAST({raw_ref} AS DOUBLE) IS NULL AND ({expr}) IS NULL THEN 1 END)"
                f" as {_coerce_bad_col}"
            )
        return select, bounded_agg, unbounded_agg
    
    # 🔧 FIX: 如果 convert_unit_filter 需要 unit 列但表没有该列，
    # 仍然应用转换（匹配 R ricu 行为：无 unit 列时按 item ID 的隐含单位转换）。
    # 例如 HiRID hgb 三个 variableid 已知为 g/L，filter='g/l' 在表上无 unit 列时
    # 应当无条件应用 *0.1 转换为 g/dL，否则后续 filter_bounds 会丢掉所有行。
    if _has_inline_convert and convert_unit_filter:
        _unit_col_name = None
        if 'unit' in raw_columns_by_lower:
            _unit_col_name = raw_columns_by_lower['unit']
        else:
            try:
                _table_cfg = data_source.config.get_table(table_name)
                _configured_unit = getattr(_table_cfg.defaults, 'unit_var', None)
                if _configured_unit:
                    _unit_col_name = raw_columns_by_lower.get(
                        str(_configured_unit).lower()
                    )
            except Exception:
                pass
        if _unit_col_name is None:
            # 表无 unit 列：按 item ID 隐含单位，filter 视为"应用此转换"提示
            import logging
            logging.getLogger(__name__).info(
                f"ℹ️ Table has no unit column; applying convert_unit with the implied unit (filter={convert_unit_filter}）"
            )
            convert_unit_filter = None  # 清空 filter，使后续直接走无条件转换分支
    
    if _has_inline_convert:
        # 构建 CASE WHEN 表达式做单位转换
        _op_sql = {"*": "*", "/": "/", "+": "+", "-": "-"}.get(convert_unit_op, "*")
        if convert_unit_filter:
            # 有单位过滤：只对匹配的行做转换
            # 使用 DuckDB regexp_matches 进行正则匹配（case-insensitive）
            _value_expr = f"CASE WHEN regexp_matches(CAST({_unit_col_name} AS VARCHAR), '(?i){convert_unit_filter}') THEN {_value_col_numeric} {_op_sql} {convert_unit_factor} ELSE {_value_col_numeric} END"
        else:
            # 无单位过滤：转换所有行
            _value_expr = f"{_value_col_numeric} {_op_sql} {convert_unit_factor}"
        _agg_value_expr, _bounded_agg, _unbounded_agg = _aggregate_select(_value_expr)
    elif value_transform:
        # 🚀 通用值转换表达式（percent_as_numeric, set_val_na, fahr_to_cels）
        # 在聚合表达式内部对转换后的原始值应用 bounds。
        _agg_value_expr, _bounded_agg, _unbounded_agg = _aggregate_select(
            value_transform
        )
    else:
        _agg_value_expr, _bounded_agg, _unbounded_agg = _aggregate_select(
            _value_col_numeric
        )
    
    _query_bounded_agg = _bounded_agg
    _query_unbounded_agg = _unbounded_agg
    unit_select = ",\n            ANY_VALUE(unit) as unit" if include_unit else ""

    def source_time_select(raw_hours, bucket_hours):
        if not retain_source_time:
            return ""
        value = value_transform or f'TRY_CAST("{value_column}" AS DOUBLE)'
        valid = [f'({value}) IS NOT NULL']
        if value_min is not None:
            valid.append(f'({value}) >= {value_min}')
        if value_max is not None:
            valid.append(f'({value}) <= {value_max}')
        from .scores.urine_output import source_time_select_sql

        return source_time_select_sql(raw_hours, bucket_hours, ' AND '.join(valid), db_name, time_col, raw_columns_lower)
    
    # R ricu 的 change_interval 聚合不按 itemid 分组:
    # 它将同一 (patient, hour) 的所有 itemid 数据池化后取 median/max 等。
    # 2026-03-11 FIX: 始终池化所有 itemid。R ricu 从不按 itemid 分组聚合。
    # 对有 convert_unit 回调的概念，_has_inline_convert 已在 SQL 中统一单位。
    # 对无回调的概念（如 resp: 8874+12266），所有 itemid 共享同一单位，池化安全。
    # 混合单位 itemid（如 AUMC pco2 的 mmHg+kPa）通过池化中位数的鲁棒性 +
    # 后续 filter_bounds (min/max) 处理。
    _group_itemid = ""
    _select_itemid = ""
    _order_itemid = ""
    
    if db_name == "aumc":
        # AUMC measuredat/admittedat share a database-wide millisecond clock.
        # The bucket boundary must be chosen *after* subtracting admittedat.
        # Flooring the absolute clock first shifts every non-hour admission and
        # can mix observations from adjacent ICU-relative hours.
        admissions_relation = _aumc_admissions_relation_sql(data_source)
        relative_bucket_minutes = (
            f"FLOOR(((o.{time_col} - a.admittedat) / 60000.0) / "
            f"{interval_minutes}) * {interval_minutes}"
        )
        # Keep the existing downstream contract: measuredat_minutes remains on
        # AUMC's absolute minute clock so _align_time_to_admission subtracts the
        # origin exactly once. Adding a floored relative bucket to admittedat
        # also preserves FLOOR semantics for negative pre-admission times.
        time_round_expr = (
            f"(a.admittedat / 60000.0 + {relative_bucket_minutes})"
        )
        output_time_expr = f"{time_round_expr} as measuredat_minutes"
        receipt_select = source_time_select(f'o.{time_col} / 3600000.0', f'({time_round_expr}) / 60.0')
        aumc_where_conditions = [
            f"o.{itemid_col} IN ({ids_str})",
            f"o.{value_column} IS NOT NULL",
            "a.admittedat IS NOT NULL",
        ]
        if patient_filter_values:
            patient_str = ", ".join(str(x) for x in patient_filter_values)
            aumc_where_conditions.append(
                f"o.{patient_filter_col} IN ({patient_str})"
            )
        # Raw path clock: measuredat and admittedat each become minutes
        # (ms / 60000), then their difference is divided by 60.
        aumc_where_clause = "WHERE " + " AND ".join(aumc_where_conditions) + _window_sql.condition(
            f"((o.{time_col} / 60000.0) - (a.admittedat / 60000.0)) / 60.0", f"o.{id_col}",
        )
        query = f"""
        SELECT 
            o.{id_col} AS {id_col},
            {output_time_expr}{_select_itemid},
            {_agg_value_expr}{unit_select}{receipt_select}
        FROM {target_relation} o
        JOIN {admissions_relation} a ON o.{id_col} = a.admissionid
        {aumc_where_clause}
        GROUP BY o.{id_col}, {time_round_expr}{_group_itemid}
        ORDER BY o.{id_col}, 2{_order_itemid}
        """
    elif db_name == "hirid":
        # 🚀 HiRID 优化: 在 DuckDB 中直接完成时间转换（datetime → 相对入院小时数）
        # 这样避免了 Python 中的 merge + 时间计算开销（从 20s 优化到 0.6s）
        # 🔧 FIX: HiRID 的 general_table 可能有多种文件名和格式
        general_path = data_source.base_path / "general_table.parquet"
        general_read_func = "read_parquet"
        if not general_path.exists():
            # R ricu 惯例使用 general.parquet
            general_alt = data_source.base_path / "general.parquet"
            if general_alt.exists():
                general_path = general_alt
            else:
                # 最后回退到 CSV
                general_csv = data_source.base_path / "general_table.csv"
                if general_csv.exists():
                    general_path = general_csv
                    general_read_func = "read_csv"
        _consumed_clock_table(data_source, "general", general_path)

        # HiRID: 使用 general 表的 admissiontime 计算相对小时数
        time_round_expr = _epoch_hours_floor_sql(f"EPOCH(o.{time_col} - CAST(a.admissiontime AS TIMESTAMP))", interval_minutes / 60)
        output_time_expr = f"{time_round_expr} as charttime"
        receipt_select = source_time_select(
            f'EPOCH(o.{time_col} - CAST(a.admissiontime AS TIMESTAMP)) / 3600.0', time_round_expr,
        )

        # 🔧 修复: 为 HiRID 的 JOIN 查询添加表别名前缀
        # 因为使用了 JOIN，列名需要明确来自哪个表
        hirid_where_clause = where_clause.replace(f"{itemid_col}", f"o.{itemid_col}")
        hirid_where_clause = hirid_where_clause.replace(
            f"{id_col} IN", f"o.{id_col} IN"
        ) + _window_sql.condition(
            f"EPOCH(o.{time_col} - CAST(a.admissiontime AS TIMESTAMP)) / 3600.0", f"o.{id_col}",
        )

        # 🚀 HiRID 内联 convert_unit
        if _has_inline_convert:
            # HiRID 内联 convert_unit: 为列名添加表别名 'o.'
            _op_sql = {"*": "*", "/": "/", "+": "+", "-": "-"}.get(convert_unit_op, "*")
            if convert_unit_filter:
                _hirid_value_expr = f"CASE WHEN regexp_matches(CAST(o.{_unit_col_name} AS VARCHAR), '(?i){convert_unit_filter}') THEN o.{value_column} {_op_sql} {convert_unit_factor} ELSE o.{value_column} END"
            else:
                _hirid_value_expr = f"o.{value_column} {_op_sql} {convert_unit_factor}"
            _hirid_agg_expr, _query_bounded_agg, _query_unbounded_agg = (
                _aggregate_select(_hirid_value_expr)
            )
        elif value_transform:
            # 🚀 通用值转换表达式 — bounds 在聚合表达式内部应用
            _vt_aliased = value_transform.replace(
                f'"{value_column}"', f'o."{value_column}"'
            )
            _hirid_agg_expr, _query_bounded_agg, _query_unbounded_agg = (
                _aggregate_select(_vt_aliased)
            )
        else:
            _hirid_value_expr = (
                f"TRY_CAST(o.{value_column} AS DOUBLE)"
                if _value_col_is_string
                else f"o.{value_column}"
            )
            _hirid_agg_expr, _query_bounded_agg, _query_unbounded_agg = (
                _aggregate_select(_hirid_value_expr)
            )
        # R ricu 不按 variableid 分组（跨 variableid 池化取聚合）
        _hirid_group_itemid = ""
        _hirid_select_itemid = ""
        _hirid_order_itemid = ""

        hirid_unit_select = (
            ",\n            ANY_VALUE(o.unit) as unit" if include_unit else ""
        )

        query = f"""
        WITH adm AS (
            SELECT patientid, CAST(admissiontime AS TIMESTAMP) as admissiontime 
            FROM {general_read_func}('{_duckdb_path(general_path)}')
        )
        SELECT 
            o.{id_col},
            {output_time_expr}{_hirid_select_itemid},
            {_hirid_agg_expr}{hirid_unit_select}{receipt_select}
        FROM {target_relation} o
        JOIN adm a ON o.{id_col} = a.patientid
        {hirid_where_clause}
        GROUP BY o.{id_col}, {time_round_expr}{_hirid_group_itemid}
        ORDER BY o.{id_col}, 2{_hirid_order_itemid}
        """
    elif db_name in ("miiv", "miiv_demo", "mimic", "mimic_demo", "nwicu"):
        # MIIV/MIMIC: charttime is absolute datetime, need JOIN with icustays to compute relative hours
        # Find icustays parquet
        icustays_path = base_path / "icustays.parquet"
        if not icustays_path.exists():
            icustays_path = base_path / "icu" / "icustays.parquet"
        if not icustays_path.exists():
            # Fallback: try CSV
            icustays_csv = base_path / "icustays.csv.gz"
            if icustays_csv.exists():
                icustays_path = icustays_csv
        _consumed_clock_table(data_source, "icustays", icustays_path)

        stay_col = "icustay_id" if db_name in ("mimic", "mimic_demo") else "stay_id"

        # Compute hours from admission: FLOOR(EPOCH(charttime - intime) / 3600)
        _interval_hours = interval_minutes / 60.0
        time_round_expr = _epoch_hours_floor_sql(f"EPOCH(TRY_CAST(o.{time_col} AS TIMESTAMP) - CAST(a.intime AS TIMESTAMP))", _interval_hours)
        output_time_expr = f"{time_round_expr} as charttime"
        receipt_select = source_time_select(
            f'EPOCH(TRY_CAST(o.{time_col} AS TIMESTAMP) - CAST(a.intime AS TIMESTAMP)) / 3600.0', time_round_expr,
        )

        # Alias value references for JOIN query
        if _has_inline_convert:
            _op_sql = {"*": "*", "/": "/", "+": "+", "-": "-"}.get(convert_unit_op, "*")
            if convert_unit_filter:
                _mimic_value_expr = f"CASE WHEN regexp_matches(CAST(o.{_unit_col_name} AS VARCHAR), '(?i){convert_unit_filter}') THEN o.{value_column} {_op_sql} {convert_unit_factor} ELSE o.{value_column} END"
            else:
                _mimic_value_expr = f"o.{value_column} {_op_sql} {convert_unit_factor}"
            _mimic_agg_expr, _query_bounded_agg, _query_unbounded_agg = (
                _aggregate_select(_mimic_value_expr)
            )
        elif value_transform:
            # 🚀 通用值转换表达式 — bounds 在聚合表达式内部应用
            _vt_aliased = value_transform.replace(
                f'"{value_column}"', f'o."{value_column}"'
            )
            _mimic_agg_expr, _query_bounded_agg, _query_unbounded_agg = (
                _aggregate_select(_vt_aliased)
            )
        else:
            _mimic_value_expr = (
                f"TRY_CAST(o.{value_column} AS DOUBLE)"
                if _value_col_is_string
                else f"o.{value_column}"
            )
            _mimic_agg_expr, _query_bounded_agg, _query_unbounded_agg = (
                _aggregate_select(_mimic_value_expr)
            )
        _mimic_unit_select = (
            ",\n            ANY_VALUE(o.unit) as unit" if include_unit else ""
        )

        # Alias WHERE clause for JOIN
        _mimic_where = where_clause.replace(f"{itemid_col}", f"o.{itemid_col}")
        _mimic_where = _mimic_where.replace(
            f"{patient_filter_col} IN", f"o.{patient_filter_col} IN"
        )
        # Also handle value_column filters
        _mimic_where = _mimic_where.replace(
            f"{value_column} >=", f"o.{value_column} >="
        )
        _mimic_where = _mimic_where.replace(
            f"{value_column} <=", f"o.{value_column} <="
        )
        _mimic_where = _mimic_where.replace(
            f"{value_column} IS NOT NULL", f"o.{value_column} IS NOT NULL"
        )
        _mimic_where += mimic_chart_quality_sql(db_name, table_name, raw_columns_by_lower.values())

        _read_func = (
            "read_csv" if str(icustays_path).endswith(".csv.gz") else "read_parquet"
        )

        if db_name == 'miiv' and table_name == 'labevents':
            query = miiv_lab_aggregation_sql(
                glob_pattern,
                f"SELECT * FROM {_read_func}('{_duckdb_path(icustays_path)}')",
                ', '.join(str(int(i)) for i in itemids), patient_ids, _interval_hours,
                _mimic_agg_expr, time_col, value_column,
                source_columns=raw_columns_lower,
                window_sql=_window_sql.condition(
                    f"EPOCH(o.{time_col} - o.intime) / 60.0 / 60.0", "o.stay_id",
                ),
            )
        elif join_left_col == "hadm_id":
            # Hospital tables (labevents, prescriptions, etc.): need rolling join
            # R ricu uses data.table rolling join with roll=-Inf on outtime:
            # - For each event, find the ICU stay with smallest outtime >= charttime (NOCB)
            # - Events after all outtimes go to the last stay (rollends=TRUE)
            # Must join with ALL stays for matching hadm_ids (not just target stays),
            # then filter to target stays after assignment.
            _target_stay_ids_str = (
                ", ".join(str(x) for x in patient_ids) if patient_ids else ""
            )

            # Build event WHERE: reuse _mimic_where but remove hadm_id patient filter
            # (we filter by hadm_id IN target_hadms instead, and by stay_id after assignment)
            _rolling_event_where = _mimic_where
            if patient_filter_col == "hadm_id" and patient_filter_values:
                _hadm_ids_str = ", ".join(str(x) for x in patient_filter_values)
                _rolling_event_where = _rolling_event_where.replace(
                    f"AND o.hadm_id IN ({_hadm_ids_str})", ""
                )

            # Time expression without table alias (for outer query on events_joined CTE)
            _outer_time_expr = f"FLOOR(EPOCH({time_col} - CAST(intime AS TIMESTAMP)) / 3600.0 / {_interval_hours}) * {_interval_hours}"
            # The episode window applies to the assigned stay's raw hour.
            _outer_window = _window_sql.condition(
                f"EPOCH({time_col} - CAST(intime AS TIMESTAMP)) / 60.0 / 60.0", stay_col,
            )
            # Value agg expression without table alias
            _outer_agg_expr = _mimic_agg_expr.replace("o.", "")
            _query_bounded_agg = _query_bounded_agg.replace("o.", "")
            _query_unbounded_agg = _query_unbounded_agg.replace("o.", "")
            # Extra columns needed in CTE for outer agg expression (e.g. unit column for convert_unit)
            _cte_extra_cols = ""
            if _has_inline_convert and convert_unit_filter and _unit_col_name:
                _cte_extra_cols = f", o.{_unit_col_name}"
            elif value_transform:
                # set_val(NA)-style value transforms can reference the configured
                # unit column even though they are not represented by
                # convert_unit_op/factor. Hospital-table rolling assignment moves
                # aggregation to an outer CTE, so that referenced unit must travel
                # with the event row (D-dimer FEU exclusion is the canonical case).
                _configured_unit_col = None
                try:
                    _configured_unit = getattr(
                        data_source.config.get_table(table_name).defaults,
                        "unit_var",
                        None,
                    )
                    if _configured_unit:
                        _configured_unit_col = raw_columns_by_lower.get(
                            str(_configured_unit).lower()
                        )
                except Exception:
                    _configured_unit_col = None
                if (
                    _configured_unit_col
                    and str(_configured_unit_col).lower()
                    in value_transform.lower()
                ):
                    _cte_extra_cols = f", o.{_configured_unit_col}"

            if patient_ids:
                # Targeted patient loading: filter hadm_ids by target stay_ids
                _hadm_filter = f"WHERE {stay_col} IN ({_target_stay_ids_str})"
                _hadm_scope_filter = (
                    "AND o.hadm_id IN (SELECT hadm_id FROM target_hadms)"
                )
                _final_stay_filter = f"AND {stay_col} IN ({_target_stay_ids_str})"

                query = f"""
                WITH target_hadms AS (
                    SELECT DISTINCT hadm_id
                    FROM {_read_func}('{_duckdb_path(icustays_path)}')
                    {_hadm_filter}
                ),
                all_stays AS (
                    SELECT {stay_col}, hadm_id, CAST(intime AS TIMESTAMP) as intime, CAST(outtime AS TIMESTAMP) as outtime
                    FROM {_read_func}('{_duckdb_path(icustays_path)}')
                    WHERE hadm_id IN (SELECT hadm_id FROM target_hadms)
                ),
                events_joined AS (
                    SELECT o.{value_column}, TRY_CAST(o.{time_col} AS TIMESTAMP) AS {time_col}, o.hadm_id{_cte_extra_cols},
                           a.{stay_col}, a.intime,
                           ROW_NUMBER() OVER (
                               PARTITION BY o.hadm_id, o.{time_col}, o.{value_column}
                               ORDER BY
                                   CASE WHEN a.outtime >= TRY_CAST(o.{time_col} AS TIMESTAMP) THEN a.outtime END ASC NULLS LAST,
                                   a.outtime DESC
                           ) as _rn
                    FROM {target_relation} o
                    JOIN all_stays a ON o.hadm_id = a.hadm_id
                    {_rolling_event_where}
                    AND o.{value_column} IS NOT NULL
                    {_hadm_scope_filter}
                )
                SELECT {stay_col} as {output_id_col},
                       {_outer_time_expr} as charttime,
                       {_outer_agg_expr}
                FROM events_joined
                WHERE _rn = 1 {_final_stay_filter}{_outer_window}
                GROUP BY {stay_col}, {_outer_time_expr}
                ORDER BY {stay_col}, 2
                """
            else:
                # ALL patients: join with all icustays, no stay_id filter
                query = f"""
                WITH all_stays AS (
                    SELECT {stay_col}, hadm_id, CAST(intime AS TIMESTAMP) as intime, CAST(outtime AS TIMESTAMP) as outtime
                    FROM {_read_func}('{_duckdb_path(icustays_path)}')
                ),
                events_joined AS (
                    SELECT o.{value_column}, TRY_CAST(o.{time_col} AS TIMESTAMP) AS {time_col}, o.hadm_id{_cte_extra_cols},
                           a.{stay_col}, a.intime,
                           ROW_NUMBER() OVER (
                               PARTITION BY o.hadm_id, o.{time_col}, o.{value_column}
                               ORDER BY
                                   CASE WHEN a.outtime >= TRY_CAST(o.{time_col} AS TIMESTAMP) THEN a.outtime END ASC NULLS LAST,
                                   a.outtime DESC
                           ) as _rn
                    FROM {target_relation} o
                    JOIN all_stays a ON o.hadm_id = a.hadm_id
                    {_rolling_event_where}
                    AND o.{value_column} IS NOT NULL
                )
                SELECT {stay_col} as {output_id_col},
                       {_outer_time_expr} as charttime,
                       {_outer_agg_expr}
                FROM events_joined
                WHERE _rn = 1{_outer_window}
                GROUP BY {stay_col}, {_outer_time_expr}
                ORDER BY {stay_col}, 2
                """
        else:
            # ICU tables (chartevents, etc.): direct JOIN on stay_id
            join_predicate = f"o.{join_left_col} = a.{join_left_col}"
            _mimic_where += _window_sql.condition(
                f"EPOCH(TRY_CAST(o.{time_col} AS TIMESTAMP) - CAST(a.intime AS TIMESTAMP)) / 60.0 / 60.0",
                f"a.{stay_col}",
            )

            query = f"""
            WITH adm AS (
                SELECT {stay_col}, hadm_id, CAST(intime AS TIMESTAMP) as intime, CAST(outtime AS TIMESTAMP) as outtime
                FROM {_read_func}('{_duckdb_path(icustays_path)}')
            )
            SELECT
                a.{output_id_col} as {output_id_col},
                {output_time_expr},
                {_mimic_agg_expr}{_mimic_unit_select}{receipt_select}
            FROM {target_relation} o
            JOIN adm a ON {join_predicate}
            {_mimic_where}
            GROUP BY a.{output_id_col}, {time_round_expr}
            ORDER BY a.{output_id_col}, 2
            """
    elif db_name in {"zhejiang_eicu", "jinhua", "zigong"}:
        # Community releases publish deidentified numeric offsets rather than
        # calendar timestamps: Zhejiang uses days, Jinhua minutes, and Zigong
        # hours. Convert to hours, subtract the generated stay origin, and
        # preserve the native encounter key.
        stays_path = _consumed_clock_table(data_source, "stays", base_path / "stays.parquet")
        _interval_hours = interval_minutes / 60.0
        source_scale = {
            "zhejiang_eicu": 24.0,
            "jinhua": 1.0 / 60.0,
            "zigong": 1.0,
        }[db_name]
        time_round_expr = (
            f"FLOOR(((TRY_CAST(o.{time_col} AS DOUBLE) * {source_scale}) "
            f"- a.intime) / {_interval_hours}) * {_interval_hours}"
        )
        if _has_inline_convert:
            _op_sql = {"*": "*", "/": "/", "+": "+", "-": "-"}.get(
                convert_unit_op, "*"
            )
            _community_value_base = (
                f"TRY_CAST(o.{value_column} AS DOUBLE)"
                if _value_col_is_string
                else f"o.{value_column}"
            )
            if convert_unit_filter:
                _community_value_expr = (
                    "CASE WHEN regexp_matches(CAST("
                    f"o.{_unit_col_name} AS VARCHAR), "
                    f"'(?i){convert_unit_filter}') THEN {_community_value_base} "
                    f"{_op_sql} {convert_unit_factor} ELSE {_community_value_base} END"
                )
            else:
                _community_value_expr = (
                    f"{_community_value_base} {_op_sql} {convert_unit_factor}"
                )
        elif value_transform:
            _community_value_expr = value_transform.replace(
                f'"{value_column}"', f'o."{value_column}"'
            )
        else:
            _community_value_expr = (
                f"TRY_CAST(o.{value_column} AS DOUBLE)"
                if _value_col_is_string
                else f"o.{value_column}"
            )
        _community_agg_expr, _query_bounded_agg, _query_unbounded_agg = (
            _aggregate_select(_community_value_expr)
        )
        community_where = where_clause.replace(
            f"{itemid_col}", f"o.{itemid_col}"
        )
        community_where = community_where.replace(
            f"{patient_filter_col} IN", f"o.{patient_filter_col} IN"
        )
        community_where = community_where.replace(
            f"{value_column} IS NOT NULL", f"o.{value_column} IS NOT NULL"
        )
        query = f"""
        SELECT
            o.{id_col} AS {id_col},
            {time_round_expr} AS charttime,
            {_community_agg_expr}
        FROM {target_relation} o
        JOIN read_parquet('{_duckdb_path(stays_path)}') a
          ON o.{id_col} = a.{id_col}
        {community_where}
        GROUP BY o.{id_col}, {time_round_expr}
        ORDER BY o.{id_col}, 2
        """
    elif db_name in ("sic", "sic_demo"):
        # SICdb Offset is relative to the primary PDMS admission, not ICU
        # admission. Anchor every bucket to cases.ICUOffset. See the official
        # CITI-USZ/SICdb schema documentation for cases.ICUOffset.
        _interval_seconds = interval_minutes * 60.0
        cases_relation = _sic_cases_relation_sql(data_source)
        time_round_expr = (
            f'FLOOR((o."Offset" - c.ICUOffset) / {_interval_seconds})'
        )
        if _interval_seconds != 3600.0:
            # charttime is ICU-relative hours: scale the bucket index by the
            # bucket length. The hourly SQL is left byte-identical.
            time_round_expr = f"({time_round_expr} * {_interval_seconds / 3600.0!r})"
        output_time_expr = f"{time_round_expr} as charttime"
        receipt_select = source_time_select('(o."Offset" - c.ICUOffset) / 3600.0', time_round_expr)

        if _has_inline_convert:
            _op_sql = {"*": "*", "/": "/", "+": "+", "-": "-"}.get(convert_unit_op, "*")
            if convert_unit_filter:
                _sic_value_expr = f"CASE WHEN regexp_matches(CAST(o.{_unit_col_name} AS VARCHAR), '(?i){convert_unit_filter}') THEN o.{value_column} {_op_sql} {convert_unit_factor} ELSE o.{value_column} END"
            else:
                _sic_value_expr = f"o.{value_column} {_op_sql} {convert_unit_factor}"
            _sic_agg_expr, _query_bounded_agg, _query_unbounded_agg = _aggregate_select(
                _sic_value_expr
            )
        elif value_transform:
            # 🚀 通用值转换表达式 — bounds 在聚合表达式内部应用
            _vt_aliased = value_transform.replace(
                f'"{value_column}"', f'o."{value_column}"'
            )
            _sic_agg_expr, _query_bounded_agg, _query_unbounded_agg = _aggregate_select(
                _vt_aliased
            )
        else:
            _sic_value_expr = (
                f"TRY_CAST(o.{value_column} AS DOUBLE)"
                if _value_col_is_string
                else f"o.{value_column}"
            )
            _sic_agg_expr, _query_bounded_agg, _query_unbounded_agg = _aggregate_select(
                _sic_value_expr
            )

        sic_where_clause = where_clause.replace(
            f"{itemid_col}", f"o.{itemid_col}"
        )
        sic_where_clause = sic_where_clause.replace(
            f"{id_col} IN", f"o.{id_col} IN"
        )
        sic_where_clause = sic_where_clause.replace(
            f"{value_column} IS NOT NULL", f"o.{value_column} IS NOT NULL"
        ) + _window_sql.condition('(o."Offset" - c.ICUOffset) / 3600.0', f"o.{id_col}")
        query = f"""
        SELECT
            o.{id_col} AS {id_col},
            {output_time_expr},
            {_sic_agg_expr}{receipt_select}
        FROM {target_relation} o
        JOIN {cases_relation} c ON o.{id_col} = c.CaseID
        {sic_where_clause}
          AND c.ICUOffset IS NOT NULL
        GROUP BY o.{id_col}, {time_round_expr}
        ORDER BY o.{id_col}, 2
        """
    elif db_name in ("eicu", "eicu_demo"):
        # eICU: time columns are already relative offsets in minutes
        # 🔧 FIX: 输出保持分钟单位（与原始数据一致），让 _align_time_to_admission 统一转换为小时
        # 之前输出小时导致 _align_time_to_admission 再除以60（双重转换）
        time_round_expr = f"FLOOR({time_col} / {interval_minutes}) * {interval_minutes}"
        output_time_expr = f"{time_round_expr} as charttime"
        receipt_select = source_time_select(f'{time_col} / 60.0', f'({time_round_expr}) / 60.0')
        default_unit_select = (
            ",\n            ANY_VALUE(unit) as unit" if include_unit else ""
        )
        eicu_read = f"{target_relation}"
        io_audit = ""
        if table_name == "intakeoutput":
            from .concept.eicu_io import io_audit_select, io_relation_sql

            eicu_read = io_relation_sql(conn, eicu_read, where_clause)
            io_audit = io_audit_select()
        eicu_where = where_clause + _window_sql.condition(f"{time_col} / 60.0", id_col)
        query = f"""
        SELECT 
            {id_col},
            {output_time_expr}{_select_itemid},
            {_agg_value_expr}{default_unit_select}{io_audit}{receipt_select}
        FROM {eicu_read}
        {eicu_where}
        GROUP BY {id_col}, {time_round_expr}{_group_itemid}
        ORDER BY {id_col}, 2{_order_itemid}
        """
    else:
        if _window_sql.active:
            raise ValueError(
                f"no ICU-relative clock for an episode window on {db_name!r}"
            )
        # Generic fallback: assume time_col is numeric in minutes
        time_round_expr = f"FLOOR({time_col} / {interval_minutes}) * {interval_minutes}"
        output_time_expr = f"{time_round_expr} as charttime"
        default_unit_select = (
            ",\n            ANY_VALUE(unit) as unit" if include_unit else ""
        )
        query = f"""
        SELECT 
            {id_col},
            {output_time_expr}{_select_itemid},
            {_agg_value_expr}{default_unit_select}
        FROM {target_relation}
        {where_clause}
        GROUP BY {id_col}, {time_round_expr}{_group_itemid}
        ORDER BY {id_col}, 2{_order_itemid}
        """
    
    def _execute_aggregation(sql: str) -> pd.DataFrame:
        lab_admissions = (
            _miiv_lab_admissions(data_source, conn, patient_ids)
            if db_name == "miiv" and table_name == "labevents" else nullcontext()
        )
        with lab_admissions:
            try:
                arrow_table = conn.execute(sql).fetch_arrow_table()
                result = _arrow_to_pandas_compat(arrow_table, split_blocks=True)
                del arrow_table
            except Exception:
                result = conn.execute(sql).fetchdf()
        if _exact_terms and value_column in result.columns:
            from .utils.exact_sum import exact_terms_to_values

            result[value_column] = exact_terms_to_values(
                result[value_column], "mean" if duckdb_agg == "AVG" else "sum"
            )
        return result

    try:
        df = finish_miiv_lab_frame(_execute_aggregation(query))
        if _coerce_bad_col in df.columns:
            from .source_bounds import record_coercion_counts

            record_coercion_counts(
                database=db_name,
                concept=source_bounds_concept or str(value_column),
                table=table_name,
                stays=patient_ids,
                frame=df,
                id_column=id_col if id_col in df.columns else df.columns[0],
                values_column=_coerce_values_col,
                non_numeric_column=_coerce_bad_col,
            )
            df = df.drop(columns=[_coerce_values_col, _coerce_bad_col])
        bounds_diagnostics = None
        if _needs_bounds_diagnostics and _raw_count_col in df.columns:
            raw_non_null = int(
                pd.to_numeric(df[_raw_count_col], errors="coerce").fillna(0).sum()
            )
            bounded_non_null = int(
                pd.to_numeric(df[_bounded_count_col], errors="coerce").fillna(0).sum()
            )
            bounded_aggregate_non_null = int(
                pd.to_numeric(df[value_column], errors="coerce").notna().sum()
            )
            # Values outside the declared bounds are dropped per row, as in
            # ricu, whatever shares this read; the counts are recorded per
            # stay (lead-r13 bounds ruling: no refusal, no unit guess).
            from .source_bounds import record_read_counts

            record_read_counts(
                database=db_name,
                concept=source_bounds_concept or str(value_column),
                table=table_name,
                stays=patient_ids,
                frame=df,
                id_column=id_col if id_col in df.columns else df.columns[0],
                raw_column=_raw_count_col,
                bounded_column=_bounded_count_col,
            )
            df = df.drop(columns=[_raw_count_col, _bounded_count_col], errors="ignore")
            bounds_diagnostics = {
                "bounds_raw_transformed_non_null": raw_non_null,
                "bounds_bounded_transformed_non_null": bounded_non_null,
                "bounds_bounded_aggregate_non_null": bounded_aggregate_non_null,
            }
            df.attrs["easyicu_bounds_loader"] = bounds_diagnostics
        if db_name in {"eicu", "eicu_demo"} and table_name == "intakeoutput":
            from .concept.eicu_io import finish_io_audit

            df = finish_io_audit(df)
        if (
            bounds_diagnostics is not None
            and not value_transform
            and not _has_inline_convert
        ):
            # The former raw-value WHERE bounds omitted groups containing only
            # invalid values. Preserve that output shape while retaining the
            # new pre-aggregation diagnostic counts.
            df = df.loc[df[value_column].notna()].reset_index(drop=True)
        if bounds_diagnostics is not None:
            df.attrs["easyicu_bounds_loader"] = bounds_diagnostics
        if db_name in ("sic", "sic_demo"):
            _mark_icu_relative_charttime(df)
        logger.info(
            "Bucketed DuckDB aggregation complete: %s itemids=%d -> %d rows",
            table_name,
            len(itemids),
            len(df),
        )
        return df
    except Exception as e:
        logger.warning("DuckDB aggregation failed: %s", e)
        raise
    finally:
        _window_sql.close()


def load_bucketed_table_multi_aggregated(
    data_source: "ICUDataSource",
    table_name: str,
    concept_itemids: Dict[str, List],
    *,
    value_column: str = "valuenum",
    interval_minutes: float = 60.0,
    patient_ids: Optional[List] = None,
    agg_func: str = "median",
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    itemid_col: Optional[str] = None,
    concept_bounds: Optional[Dict[str, Dict[str, Optional[float]]]] = None,
    icu_window: Optional["IcuEpisodeWindow"] = None,
) -> pd.DataFrame:
    """
    Batch-load multiple concepts from the same long table in one DuckDB scan.

    Supports all 6 ICU databases (MIIV, MIMIC, AUMC, HiRID, SIC, eICU).
    Each concept is pivoted via CASE WHEN + AGG, producing one column per concept.
    """
    import duckdb

    if not concept_itemids:
        return pd.DataFrame()

    db_name = data_source.config.name if hasattr(data_source.config, 'name') else 'unknown'
    _base_db = db_name.replace('_demo', '')
    base_path = data_source.base_path

    # ── DB-specific defaults ───────────────────────────────────
    _db_defaults = {
        'miiv':  {'id_col': 'stay_id',           'time_col': 'charttime',        'itemid_col': 'itemid'},
        'mimic': {'id_col': 'icustay_id',        'time_col': 'charttime',        'itemid_col': 'itemid'},
        'aumc':  {'id_col': 'admissionid',       'time_col': 'measuredat',       'itemid_col': 'itemid'},
        'hirid': {'id_col': 'patientid',         'time_col': 'datetime',         'itemid_col': 'variableid'},
        'sic':   {'id_col': 'CaseID',            'time_col': 'Offset',           'itemid_col': 'DataID'},
        'eicu':  {'id_col': 'patientunitstayid', 'time_col': 'labresultoffset',  'itemid_col': 'labname'},
        'nwicu': {'id_col': 'stay_id',           'time_col': 'charttime',        'itemid_col': 'itemid'},
    }
    defaults = _db_defaults.get(_base_db, {})
    if id_col is None:
        id_col = defaults.get('id_col', 'stay_id')
    if time_col is None:
        time_col = defaults.get('time_col', 'charttime')
    if itemid_col is None:
        itemid_col = defaults.get('itemid_col', 'itemid')

    # ── Detect if itemids are strings (e.g. eICU labname) ─────
    ids_are_strings = any(
        isinstance(x, str) for ids in concept_itemids.values() for x in ids
    )

    # ── Collect all itemids ────────────────────────────────────
    if ids_are_strings:
        all_itemids = sorted({str(x) for ids in concept_itemids.values() for x in ids})
    else:
        all_itemids = sorted({int(x) for ids in concept_itemids.values() for x in ids})

    if not data_source.resolve_target_files(table_name, consume=False):  # existence probe
        raise ValueError(f"Cannot find parquet source for {table_name}")

    conn = _get_duckdb_connection()
    from .utils.icu_window import IcuWindowSql

    _window_sql = IcuWindowSql(conn, icu_window)

    target_files = data_source.resolve_target_files(table_name, itemid_col, all_itemids)
    if not target_files:
        return pd.DataFrame()
    glob_pattern = "[" + ", ".join(_duckdb_sql_literal(_duckdb_path(f)) for f in target_files) + "]"
    target_relation = storage_layout.parquet_relation(target_files)

    # ── Aggregation ────────────────────────────────────────
    agg_map = {'median': 'MEDIAN', 'mean': 'AVG', 'max': 'MAX', 'min': 'MIN', 'first': 'FIRST', 'sum': 'SUM'}
    duckdb_agg = agg_map.get(agg_func, 'MEDIAN')
    # Sum and mean return each group's terms (order-independent exact collapse).
    _multi_exact = duckdb_agg in ("SUM", "AVG")

    def _multi_agg(expr: str) -> str:
        return f"LIST({expr})" if _multi_exact else f"{duckdb_agg}({expr})"

    _interval_hours = interval_minutes / 60.0
    _interval_seconds = interval_minutes * 60.0

    # ── Build CASE WHEN select expressions ─────────────────
    # A bounded concept also counts its values before and after the bounds;
    # the per-stay counts are recorded (source_bounds), never used to decide.
    _multi_raw_prefix = "__easyicu_multi_raw_non_null_"
    _multi_bounded_prefix = "__easyicu_multi_bounded_non_null_"
    _multi_bounded = []  # (concept, diagnostic suffix, bounds)
    # A VARCHAR value column is cast per row, and its non-null values that do
    # not convert are counted in the same query (B-IMPLICIT-GATE).
    _multi_coerce_values = "__easyicu_multi_coerce_values_"
    _multi_coerce_bad = "__easyicu_multi_coerce_non_numeric_"
    try:
        _value_type = conn.execute(
            f"DESCRIBE SELECT {value_column} FROM {target_relation} LIMIT 0"
        ).fetchall()
        _multi_value_is_string = bool(_value_type) and (
            str(_value_type[0][1]).upper().startswith(("VARCHAR", "STRING", "TEXT"))
        )
    except Exception:
        _multi_value_is_string = False
    from .source_bounds import scope_active as _coercion_scope_active

    _multi_count_coercion = _multi_value_is_string and _coercion_scope_active()

    def _concept_select_exprs(prefix: str) -> List[str]:
        exprs = []
        raw_value = f"{prefix}{value_column}"
        value = f"TRY_CAST({raw_value} AS DOUBLE)" if _multi_value_is_string else raw_value
        for position, (concept_name, ids) in enumerate(concept_itemids.items()):
            if ids_are_strings:
                ids_sql = ", ".join(f"'{x}'" for x in ids)
            else:
                ids_sql = ", ".join(str(int(x)) for x in ids)
            bounds = (concept_bounds or {}).get(concept_name, {})
            item_match = f"{prefix}{itemid_col} IN ({ids_sql})"
            value_conditions = [item_match]
            if bounds.get("min") is not None:
                value_conditions.append(f"{value} >= {bounds['min']}")
            if bounds.get("max") is not None:
                value_conditions.append(f"{value} <= {bounds['max']}")
            case_when = " AND ".join(value_conditions)
            exprs.append(
                f"{_multi_agg(f'CASE WHEN {case_when} THEN {value} END')} AS {concept_name}"
            )
            if _multi_count_coercion:
                exprs.append(
                    f"COUNT(CASE WHEN {item_match} THEN {raw_value} END) "
                    f"AS {_multi_coerce_values}{position}"
                )
                exprs.append(
                    f"COUNT(CASE WHEN {item_match} THEN {raw_value} END) - "
                    f"COUNT(CASE WHEN {item_match} THEN {value} END) "
                    f"AS {_multi_coerce_bad}{position}"
                )
            if bounds.get("min") is not None or bounds.get("max") is not None:
                exprs.append(
                    f"COUNT(CASE WHEN {item_match} THEN {value} END) "
                    f"AS {_multi_raw_prefix}{position}"
                )
                exprs.append(
                    f"COUNT(CASE WHEN {case_when} THEN {value} END) "
                    f"AS {_multi_bounded_prefix}{position}"
                )
        return exprs

    for _position, _concept in enumerate(concept_itemids):
        _bounds = (concept_bounds or {}).get(_concept, {})
        if _bounds.get("min") is not None or _bounds.get("max") is not None:
            _multi_bounded.append((_concept, _position, _bounds))

    select_exprs = _concept_select_exprs("o.")
    select_sql = ",\n            ".join(select_exprs)

    if ids_are_strings:
        all_ids_sql = ", ".join(f"'{x}'" for x in all_itemids)
    else:
        all_ids_sql = ", ".join(str(int(x)) for x in all_itemids)

    # ── DB-specific patient filter ─────────────────────────
    def _patient_clause(filter_col, values):
        if not values:
            return ""
        literals = ", ".join(_duckdb_sql_literal(x) for x in values)
        return f" AND o.{filter_col} IN ({literals})"

    non_null_clause = f" AND o.{value_column} IS NOT NULL"

    # ── DB-specific query construction ─────────────────────
    if _base_db in ('hirid', 'aumc', 'sic', 'eicu'):
        # These branches filter ``o.{id_col} IN patient_ids`` directly.
        target_files, glob_pattern, target_relation = _narrow_to_stays(
            data_source, table_name, itemid_col, all_itemids, target_files,
            id_col, patient_ids,
        )
    if _base_db in ('miiv', 'mimic', 'nwicu'):
        stay_col = 'icustay_id' if _base_db == 'mimic' else 'stay_id'
        icustays_path = base_path / 'icustays.parquet'
        if not icustays_path.exists():
            icustays_path = base_path / 'icu' / 'icustays.parquet'
        if not icustays_path.exists() and (base_path / 'icustays.csv.gz').exists():
            icustays_path = base_path / 'icustays.csv.gz'
        _consumed_clock_table(data_source, 'icustays', icustays_path)
        _read_func = 'read_csv' if str(icustays_path).endswith('.csv.gz') else 'read_parquet'

        # hadm_id mapping for hospital tables (labevents etc.)
        raw_columns = data_source._get_parquet_columns_for_files(target_files)
        if not raw_columns:
            try:
                raw_columns = {col[0] for col in conn.execute(
                    f"SELECT * FROM {target_relation} LIMIT 0"
                ).description}
            except TYPED_VALUE_FAILURES:
                raise  # a typed failure keeps its type (D10D)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not inspect Parquet schema for {table_name!r}"
                ) from exc
        # 🔧 FIX 2026-05-11: MIMIC-III 1.4 早期转换的 parquet 列名为大写 (HADM_ID/ICUSTAY_ID)，
        # 而 Python 端 `in` 判断区分大小写，会错判 hospital_tables 是否需要 hadm_id rolling join。
        # DuckDB 本身 case-insensitive，所以 SQL 端无需改动，只需要这里小写化比较。
        raw_columns_lower = {str(c).lower() for c in raw_columns}
        non_null_clause += mimic_chart_quality_sql(db_name, table_name, raw_columns)
        patient_filter_col = id_col
        patient_filter_values = patient_ids
        join_left_col = id_col
        output_id_col = stay_col
        hospital_tables = {'prescriptions', 'labevents', 'microbiologyevents', 'emar', 'pharmacy', 'services'}
        _needs_hadm_join = (table_name in hospital_tables
                and id_col not in raw_columns_lower and 'hadm_id' in raw_columns_lower)
        if _needs_hadm_join:
            join_left_col = 'hadm_id'
            patient_filter_col = 'hadm_id'
            if patient_ids:
                try:
                    icustays_tbl = data_source.load_table(
                        'icustays', columns=[stay_col, 'hadm_id', 'intime', 'outtime'],
                        filters=[FilterSpec(column=stay_col, op=FilterOp.IN, value=patient_ids)],
                        verbose=False)
                    icustays_df = icustays_tbl.dataframe()
                    mapped = icustays_df['hadm_id'].dropna().unique().tolist() if 'hadm_id' in icustays_df.columns else []
                    if mapped:
                        patient_filter_values = mapped
                except storage_layout.StorageIntegrityError:
                    raise
                except Exception:
                    pass

        p_clause = _patient_clause(patient_filter_col, patient_filter_values)
        if not _needs_hadm_join:
            target_files, glob_pattern, target_relation = _narrow_to_stays(
                data_source, table_name, itemid_col, all_itemids, target_files,
                id_col, patient_ids,
            )
        time_round_expr = _epoch_hours_floor_sql(f"EPOCH(o.{time_col} - CAST(a.intime AS TIMESTAMP))", _interval_hours)

        if _base_db == 'miiv' and table_name == 'labevents':
            query = miiv_lab_aggregation_sql(
                glob_pattern,
                f"SELECT * FROM {_read_func}('{_duckdb_path(icustays_path)}')",
                all_ids_sql, patient_ids, _interval_hours, select_sql, time_col, value_column,
                source_columns=raw_columns_lower,
                window_sql=_window_sql.condition(
                    f"EPOCH(o.{time_col} - o.intime) / 60.0 / 60.0", "o.stay_id",
                ),
            )
        elif join_left_col == 'hadm_id':
            # Hospital tables (labevents): need rolling join to assign events to correct ICU stay
            # Matches the single-concept load_bucketed_table_aggregated rolling JOIN approach

            # Outer time expression without table alias (for outer query on events_joined CTE)
            _outer_time_expr = f"FLOOR(EPOCH({time_col} - CAST(intime AS TIMESTAMP)) / 3600.0 / {_interval_hours}) * {_interval_hours}"
            _outer_window = _window_sql.condition(
                f"EPOCH({time_col} - CAST(intime AS TIMESTAMP)) / 60.0 / 60.0", stay_col,
            )
            # Outer select expressions without table alias
            _outer_select_exprs = _concept_select_exprs("")
            _outer_select_sql = ",\n                ".join(_outer_select_exprs)

            if patient_ids:
                _target_stay_ids_str = ", ".join(str(x) for x in patient_ids)
                query = f"""
                WITH target_hadms AS (
                    SELECT DISTINCT hadm_id
                    FROM {_read_func}('{_duckdb_path(icustays_path)}')
                    WHERE {stay_col} IN ({_target_stay_ids_str})
                ),
                all_stays AS (
                    SELECT {stay_col}, hadm_id, CAST(intime AS TIMESTAMP) as intime, CAST(outtime AS TIMESTAMP) as outtime
                    FROM {_read_func}('{_duckdb_path(icustays_path)}')
                    WHERE hadm_id IN (SELECT hadm_id FROM target_hadms)
                ),
                events_joined AS (
                    SELECT o.{value_column}, TRY_CAST(o.{time_col} AS TIMESTAMP) AS {time_col}, o.hadm_id, o.{itemid_col},
                           a.{stay_col}, a.intime,
                           ROW_NUMBER() OVER (
                               PARTITION BY o.hadm_id, o.{time_col}, o.{itemid_col}, o.{value_column}
                               ORDER BY
                                   CASE WHEN a.outtime >= TRY_CAST(o.{time_col} AS TIMESTAMP) THEN a.outtime END ASC NULLS LAST,
                                   a.outtime DESC
                           ) as _rn
                    FROM {target_relation} o
                    JOIN all_stays a ON o.hadm_id = a.hadm_id
                    WHERE o.{itemid_col} IN ({all_ids_sql})
                    AND o.{value_column} IS NOT NULL
                    AND o.hadm_id IN (SELECT hadm_id FROM target_hadms)
                )
                SELECT {stay_col} AS {output_id_col},
                       {_outer_time_expr} AS charttime,
                       {_outer_select_sql}
                FROM events_joined
                WHERE _rn = 1 AND {stay_col} IN ({_target_stay_ids_str}){_outer_window}
                GROUP BY {stay_col}, {_outer_time_expr}
                ORDER BY {stay_col}, 2
                """
            else:
                # ALL patients: no stay_id filter
                query = f"""
                WITH all_stays AS (
                    SELECT {stay_col}, hadm_id, CAST(intime AS TIMESTAMP) as intime, CAST(outtime AS TIMESTAMP) as outtime
                    FROM {_read_func}('{_duckdb_path(icustays_path)}')
                ),
                events_joined AS (
                    SELECT o.{value_column}, TRY_CAST(o.{time_col} AS TIMESTAMP) AS {time_col}, o.hadm_id, o.{itemid_col},
                           a.{stay_col}, a.intime,
                           ROW_NUMBER() OVER (
                               PARTITION BY o.hadm_id, o.{time_col}, o.{itemid_col}, o.{value_column}
                               ORDER BY
                                   CASE WHEN a.outtime >= TRY_CAST(o.{time_col} AS TIMESTAMP) THEN a.outtime END ASC NULLS LAST,
                                   a.outtime DESC
                           ) as _rn
                    FROM {target_relation} o
                    JOIN all_stays a ON o.hadm_id = a.hadm_id
                    WHERE o.{itemid_col} IN ({all_ids_sql})
                    AND o.{value_column} IS NOT NULL
                )
                SELECT {stay_col} AS {output_id_col},
                       {_outer_time_expr} AS charttime,
                       {_outer_select_sql}
                FROM events_joined
                WHERE _rn = 1{_outer_window}
                GROUP BY {stay_col}, {_outer_time_expr}
                ORDER BY {stay_col}, 2
                """
        else:
            # Direct join (stay_id in parquet, e.g. chartevents). A source
            # converted with text clocks binds the event time as VARCHAR,
            # which the episode-window predicate cannot subtract; parse it
            # strictly (an unparseable clock raises) and leave typed clocks
            # exactly as they were.
            _time_types = {
                str(row[0]).lower(): str(row[1]).upper()
                for row in conn.execute(
                    f"DESCRIBE SELECT {time_col} FROM {target_relation}"
                ).fetchall()
            }
            if _time_types.get(str(time_col).lower()) == "VARCHAR":
                _event_time = f"CAST(o.{time_col} AS TIMESTAMP)"
                time_round_expr = time_round_expr.replace(f"o.{time_col}", _event_time)
            else:
                _event_time = f"o.{time_col}"
            _direct_window = _window_sql.condition(
                f"EPOCH({_event_time} - CAST(a.intime AS TIMESTAMP)) / 60.0 / 60.0", f"a.{stay_col}",
            )
            join_pred = f"o.{join_left_col} = a.{join_left_col}"
            query = f"""
            WITH adm AS (
                SELECT {stay_col}, hadm_id, CAST(intime AS TIMESTAMP) as intime, CAST(outtime AS TIMESTAMP) as outtime
                FROM {_read_func}('{_duckdb_path(icustays_path)}')
            )
            SELECT a.{output_id_col} AS {output_id_col}, {time_round_expr} AS charttime,
                {select_sql}
            FROM {target_relation} o
            JOIN adm a ON {join_pred}
            WHERE o.{itemid_col} IN ({all_ids_sql}){p_clause}{non_null_clause}{_direct_window}
            GROUP BY a.{output_id_col}, {time_round_expr}
            ORDER BY a.{output_id_col}, 2
            """

    elif _base_db == 'hirid':
        general_path = base_path / 'general_table.parquet'
        gen_read = 'read_parquet'
        if not general_path.exists():
            general_alt = base_path / 'general.parquet'
            if general_alt.exists():
                general_path = general_alt
            else:
                general_csv = base_path / 'general_table.csv'
                if general_csv.exists():
                    general_path = general_csv
                    gen_read = 'read_csv'
        _consumed_clock_table(data_source, 'general', general_path)
        p_clause = _patient_clause(id_col, patient_ids) + _window_sql.condition(
            f"EPOCH(o.{time_col} - CAST(a.admissiontime AS TIMESTAMP)) / 3600.0", f"o.{id_col}",
        )
        time_round_expr = _epoch_hours_floor_sql(f"EPOCH(o.{time_col} - CAST(a.admissiontime AS TIMESTAMP))", _interval_hours)
        query = f"""
        WITH adm AS (
            SELECT patientid, CAST(admissiontime AS TIMESTAMP) as admissiontime
            FROM {gen_read}('{_duckdb_path(general_path)}')
        )
        SELECT o.{id_col} AS {id_col}, {time_round_expr} AS charttime,
            {select_sql}
        FROM {target_relation} o
        JOIN adm a ON o.{id_col} = a.patientid
        WHERE o.{itemid_col} IN ({all_ids_sql}){p_clause}{non_null_clause}
        GROUP BY o.{id_col}, {time_round_expr}
        ORDER BY o.{id_col}, 2
        """

    elif _base_db == 'aumc':
        p_clause = _patient_clause(id_col, patient_ids) + _window_sql.condition(
            f"((o.{time_col} / 60000.0) - (a.admittedat / 60000.0)) / 60.0", f"o.{id_col}",
        )
        admissions_relation = _aumc_admissions_relation_sql(data_source)
        relative_bucket_minutes = (
            f"FLOOR(((o.{time_col} - a.admittedat) / 60000.0) / "
            f"{interval_minutes}) * {interval_minutes}"
        )
        # Preserve the measuredat_minutes contract consumed by
        # ConceptResolver._align_time_to_admission while anchoring the bucket
        # itself to ICU admission rather than the database-wide clock.
        time_round_expr = (
            f"(a.admittedat / 60000.0 + {relative_bucket_minutes})"
        )
        query = f"""
        SELECT o.{id_col} AS {id_col}, {time_round_expr} AS measuredat_minutes,
            {select_sql}
        FROM {target_relation} o
        JOIN {admissions_relation} a ON o.{id_col} = a.admissionid
        WHERE o.{itemid_col} IN ({all_ids_sql}){p_clause}{non_null_clause}
            AND a.admittedat IS NOT NULL
        GROUP BY o.{id_col}, {time_round_expr}
        ORDER BY o.{id_col}, 2
        """

    elif _base_db == 'sic':
        p_clause = _patient_clause(id_col, patient_ids)
        _time_ref = f'o."{time_col}"' if time_col == 'Offset' else f'o.{time_col}'
        p_clause += _window_sql.condition(f"({_time_ref} - c.ICUOffset) / 3600.0", f"o.{id_col}")
        cases_relation = _sic_cases_relation_sql(data_source)
        time_round_expr = (
            f"FLOOR(({_time_ref} - c.ICUOffset) / {_interval_seconds})"
        )
        query = f"""
        SELECT o.{id_col} AS {id_col}, {time_round_expr} AS charttime,
            {select_sql}
        FROM {target_relation} o
        JOIN {cases_relation} c ON o.{id_col} = c.CaseID
        WHERE o.{itemid_col} IN ({all_ids_sql}){p_clause}{non_null_clause}
            AND c.ICUOffset IS NOT NULL
        GROUP BY o.{id_col}, {time_round_expr}
        ORDER BY o.{id_col}, 2
        """

    elif _base_db == 'eicu':
        p_clause = _patient_clause(id_col, patient_ids)
        # Output hours (not minutes) — consistent with load_wide_table_aggregated
        # Batch results bypass _align_time_to_admission, so must output hours directly
        time_round_expr = f"FLOOR(o.{time_col} / {interval_minutes})"
        eicu_read = f"{target_relation}"
        io_audit = ""
        if table_name == "intakeoutput":
            from .concept.eicu_io import io_audit_select, io_relation_sql

            # Keep the alias inside this subquery for the shared selector SQL.
            raw_filter = f"WHERE o.{itemid_col} IN ({all_ids_sql}){p_clause}{non_null_clause}"
            eicu_read = io_relation_sql(conn, eicu_read + " o", raw_filter)
            io_audit = io_audit_select()
        eicu_window = _window_sql.condition(f"o.{time_col} / 60.0", f"o.{id_col}")
        query = f"""
        SELECT o.{id_col} AS {id_col}, {time_round_expr} AS charttime,
            {select_sql}{io_audit}
        FROM {eicu_read} o
        WHERE o.{itemid_col} IN ({all_ids_sql}){p_clause}{non_null_clause}{eicu_window}
        GROUP BY o.{id_col}, {time_round_expr}
        ORDER BY o.{id_col}, 2
        """

    else:
        raise ValueError(f"Unsupported database for multi-concept batch: {db_name}")

    query = query.replace(f"read_parquet({glob_pattern}, union_by_name=true)", target_relation)
    lab_admissions = (
        _miiv_lab_admissions(data_source, conn, patient_ids)
        if _base_db == "miiv" and table_name == "labevents" else nullcontext()
    )
    try:
        with lab_admissions:
            try:
                arrow_table = conn.execute(query).fetch_arrow_table()
                df = _arrow_to_pandas_compat(arrow_table, split_blocks=True)
                del arrow_table
            except Exception as error:
                _raise_if_duckdb_interrupted(error)
                try:
                    df = conn.execute(query).fetchdf()
                except Exception as fallback_error:
                    _raise_if_duckdb_interrupted(fallback_error)
                    raise
    finally:
        _window_sql.close()
    if _multi_exact:
        from .utils.exact_sum import exact_terms_to_values

        for _concept in concept_itemids:
            if _concept in df.columns:
                df[_concept] = exact_terms_to_values(
                    df[_concept], "mean" if duckdb_agg == "AVG" else "sum"
                )
    if _multi_count_coercion:
        from .source_bounds import record_coercion_counts

        _coerce_id = id_col if id_col in df.columns else (df.columns[0] if len(df.columns) else None)
        _coerce_columns = []
        for _position, _concept in enumerate(concept_itemids):
            _values_col = f"{_multi_coerce_values}{_position}"
            _bad_col = f"{_multi_coerce_bad}{_position}"
            _coerce_columns += [_values_col, _bad_col]
            if _values_col in df.columns and _coerce_id is not None:
                record_coercion_counts(
                    database=db_name, concept=_concept, table=table_name, stays=patient_ids,
                    frame=df, id_column=_coerce_id, values_column=_values_col,
                    non_numeric_column=_bad_col,
                )
        df = df.drop(columns=[c for c in _coerce_columns if c in df.columns])
    if _multi_bounded:
        from .source_bounds import record_read_counts

        _diagnostic_columns = []
        _audit_id = id_col if id_col in df.columns else (df.columns[0] if len(df.columns) else None)
        for _concept, _position, _bounds in _multi_bounded:
            _raw_col = f"{_multi_raw_prefix}{_position}"
            _bounded_col = f"{_multi_bounded_prefix}{_position}"
            _diagnostic_columns += [_raw_col, _bounded_col]
            if _raw_col not in df.columns or _audit_id is None:
                continue
            record_read_counts(
                database=db_name, concept=_concept, table=table_name, stays=patient_ids,
                frame=df, id_column=_audit_id, raw_column=_raw_col, bounded_column=_bounded_col,
            )
        df = df.drop(columns=_diagnostic_columns, errors="ignore")
    df = finish_miiv_lab_frame(df)
    if _base_db == "sic":
        _mark_icu_relative_charttime(df)
    logger.info(
        "Bucketed multi-concept DuckDB aggregation complete: %s concepts=%d itemids=%d -> %d rows",
        table_name,
        len(concept_itemids),
        len(all_itemids),
        len(df),
    )
    if _base_db == "eicu" and table_name == "intakeoutput":
        from .concept.eicu_io import finish_io_audit

        df = finish_io_audit(df)
    return df


def _resolve_wide_column_batch_size(value_count: int) -> int:
    """Choose how many wide-table median states to aggregate per query."""
    import os

    if value_count < 1:
        return 1
    raw_limit = os.environ.get("EASYICU_WIDE_COLUMN_BATCH_SIZE")
    if raw_limit:
        try:
            return min(value_count, max(1, int(raw_limit)))
        except ValueError:
            logger.warning(
                "Ignoring invalid EASYICU_WIDE_COLUMN_BATCH_SIZE=%r",
                raw_limit,
            )
    try:
        from .runtime.parallel_config import get_global_config

        if get_global_config().total_memory_gb <= 16:
            return min(value_count, 2)
    except Exception:
        pass
    return value_count


def _release_wide_chunk_memory() -> None:
    """Release temporary query buffers between constrained wide-column chunks."""
    import gc
    import sys

    gc.collect()
    try:
        import pyarrow as pa

        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if malloc_trim is not None:
                malloc_trim(0)
        except Exception:
            pass


def load_wide_table_aggregated(
    data_source: "ICUDataSource",
    table_name: str,
    value_columns: List[str],
    interval_hours: float = 1.0,
    patient_ids: Optional[List] = None,
    agg_func: str = 'median',  # 'median' (default, matches R ricu), 'first', 'mean', 'max', 'min'
    column_bounds: Optional[dict] = None,  # {col_name: (min_val, max_val)} for pre-aggregation filtering
    icu_window: Optional["IcuEpisodeWindow"] = None,
    column_concepts: Optional[dict] = None,  # {col_name: [concept, ...]} names the bounds counts
) -> pd.DataFrame:
    """
    🚀 高性能宽表批量加载：在DuckDB中完成聚合和去重

    针对eICU vitalperiodic等宽表优化，一次加载多个概念列，
    直接在DuckDB中完成小时聚合，避免pandas后处理开销。

    Args:
        data_source: ICU数据源
        table_name: 表名（如'vitalperiodic'）
        value_columns: 需要加载的值列列表（如['heartrate', 'respiration']）
        interval_hours: 时间聚合间隔（小时）
        patient_ids: 可选的患者ID过滤
        agg_func: 聚合函数（'first', 'mean', 'max', 'min'）

    Returns:
        聚合后的DataFrame，包含id列、时间列和所有值列

    Example:
        >>> df = load_wide_table_aggregated(
        ...     data_source, 'vitalperiodic',
        ...     ['heartrate', 'respiration', 'sao2'],
        ...     interval_hours=1.0
        ... )
        >>> # 返回: patientunitstayid | charttime | heartrate | respiration | sao2
    """
    import duckdb
    
    # 获取表配置
    if patient_ids is not None and len(patient_ids) == 0:
        return pd.DataFrame()
    table_cfg = data_source.config.get_table(table_name)
    
    # 确定ID列和时间列
    id_col = table_cfg.defaults.id_var
    if not id_col:
        icustay_cfg = data_source.config.id_configs.get('icustay')
        id_col = icustay_cfg.id if icustay_cfg else 'patientunitstayid'
    
    time_col = table_cfg.defaults.index_var or 'observationoffset'

    # DuckDB's MEDIAN keeps one aggregate state per output group and value
    # column.  On a full eICU batch, six simultaneous vital columns exceeded
    # 16 GiB even with a 2 GB DuckDB memory_limit because complex aggregate
    # state and result buffers are not all governed by that setting.  Keep the
    # same patient batch, but scan a bounded number of value columns per query
    # and reassemble their identical key grids afterwards.
    column_batch_size = _resolve_wide_column_batch_size(len(value_columns))
    if len(value_columns) > column_batch_size:
        combined = None
        key_columns = [id_col, "charttime"]
        for start in range(0, len(value_columns), column_batch_size):
            column_chunk = value_columns[start : start + column_batch_size]
            chunk = load_wide_table_aggregated(
                data_source,
                table_name,
                column_chunk,
                interval_hours=interval_hours,
                patient_ids=patient_ids,
                agg_func=agg_func,
                column_bounds=column_bounds,
                icu_window=icu_window,
                column_concepts=column_concepts,
            )
            chunk = chunk.sort_values(
                key_columns,
                kind="mergesort",
                ignore_index=True,
            )
            if combined is None:
                combined = chunk
                continue
            if not combined[key_columns].equals(chunk[key_columns]):
                raise ValueError(
                    "wide-table column chunks produced different key grids"
                )
            for column in column_chunk:
                if column in chunk.columns:
                    combined[column] = chunk[column].to_numpy(copy=False)
            del chunk
            _release_wide_chunk_memory()
        return combined if combined is not None else pd.DataFrame()
    
    # 确定数据目录
    table_path = data_source.resolve_loader_from_disk(table_name)
    if table_path is None:
        raise ValueError(f"Cannot find data for table {table_name}")
    
    # table_path 返回 Path 对象
    directory = table_path if isinstance(table_path, Path) else Path(table_path)
    
    # The storage policy's validated set, in the former glob's order.  A
    # bucket root has no top-level Parquet (the glob matched nothing, and the
    # caller fell back to per-concept loading); a CSV is not Parquet.
    if not (directory.is_dir() or directory.suffix.lower() in {".parquet", ".pq"}):
        raise ValueError(f"wide_table_not_parquet: {table_name}")
    wide_files = data_source.resolve_target_files(table_name, loader=directory)
    if not wide_files or any(f.parent.name.startswith("bucket_id=") for f in wide_files):
        raise ValueError(f"wide_table_not_flat_parquet: {table_name}")
    wide_list = "[" + ", ".join(f"'{_duckdb_path(f)}'" for f in wide_files) + "]"
    
    # 构建DuckDB聚合函数映射 (median为R ricu默认)
    agg_map = {
        'median': 'MEDIAN',  # R ricu default
        'first': 'FIRST',
        'mean': 'AVG',
        'max': 'MAX', 
        'min': 'MIN',
        'sum': 'SUM',
    }
    duckdb_agg = agg_map.get(agg_func, 'MEDIAN')
    # Sum and mean return each group's terms (order-independent exact collapse).
    _wide_exact = duckdb_agg in ("SUM", "AVG")

    def _wide_agg(expr: str) -> str:
        return f"LIST({expr})" if _wide_exact else f"{duckdb_agg}({expr})"
    
    # 🚀 perf: register patient_ids as a DuckDB view rather than embedding
    # tens of thousands of literals into a SQL IN list (which inflates plan
    # time and breaks the parquet predicate pushdown path).
    conn = _get_duckdb_connection()
    from .utils.icu_window import IcuWindowSql

    _window_sql = IcuWindowSql(conn, icu_window)
    db_name = getattr(data_source.config, "name", "")
    if _window_sql.active and db_name not in {"eicu", "eicu_demo"}:
        raise ValueError(
            f"no ICU-relative clock for an episode window on wide table {table_name!r} ({db_name!r})"
        )
    where_clause = ""
    _wide_pid_view = None
    if patient_ids:
        _wide_pid_view = "_easyicu_wide_pids"
        conn.register(_wide_pid_view, pd.DataFrame({id_col: list(patient_ids)}))
        where_clause = f"WHERE {id_col} IN (SELECT {id_col} FROM {_wide_pid_view})"
    # eICU offsets are minutes from unit admission; the raw path divides by 60.
    _wide_window = _window_sql.condition(f"{time_col} / 60.0", id_col)
    if _wide_window:
        where_clause = (where_clause or "WHERE TRUE") + _wide_window

    # 🚀 优化：单个 GROUP BY 替代 per-column CTE + FULL OUTER JOIN
    # MEDIAN() 自动忽略 NULL，不需要 WHERE col IS NOT NULL 分支
    # 单次扫描，单次 GROUP BY，无 FULL OUTER JOIN 中间结果膨胀
    # 🔧 FIX: 使用 CASE WHEN 实现 per-column filter_bounds（R ricu pre-aggregation filtering）
    # 将超出 [min, max] 范围的值替换为 NULL，这样 MEDIAN 会忽略它们
    # A bounded column also counts its values before and after the bounds; the
    # per-stay counts are recorded (source_bounds), never used to decide.
    _wide_raw_prefix = "__easyicu_wide_raw_non_null_"
    _wide_bounded_prefix = "__easyicu_wide_bounded_non_null_"
    _wide_bounded = []  # (column, position, (min, max))
    for _position, _column in enumerate(value_columns):
        _bounds = (column_bounds or {}).get(_column)
        if _bounds and (_bounds[0] is not None or _bounds[1] is not None):
            _wide_bounded.append((_column, _position, _bounds))
    if column_bounds:
        agg_parts = []
        for position, col in enumerate(value_columns):
            bounds = column_bounds.get(col)
            if bounds:
                vmin, vmax = bounds
                conditions = []
                if vmin is not None:
                    conditions.append(f"{col} >= {vmin}")
                if vmax is not None:
                    conditions.append(f"{col} <= {vmax}")
                filter_expr = " AND ".join(conditions)
                agg_parts.append(f"{_wide_agg(f'CASE WHEN {filter_expr} THEN {col} END')} as {col}")
                if conditions:
                    agg_parts.append(
                        f"COUNT({col}) as {_wide_raw_prefix}{position}"
                    )
                    agg_parts.append(
                        f"COUNT(CASE WHEN {filter_expr} THEN {col} END) "
                        f"as {_wide_bounded_prefix}{position}"
                    )
            else:
                agg_parts.append(f"{_wide_agg(col)} as {col}")
        agg_exprs = ", ".join(agg_parts)
    else:
        agg_exprs = ", ".join(f"{_wide_agg(col)} as {col}" for col in value_columns)

    # 🚀 perf B1: same-directory bucket parquets share schema (the bucket
    # converter writes them in one pass). Drop union_by_name=true so DuckDB
    # does not pre-sweep every file's metadata for schema reconciliation —
    # on slow filesystems this dominated wall-clock. Fall back to
    # union_by_name=true if the fast path raises a schema-mismatch error.
    # The direct wide-result path publishes these rows without another sort.
    # Match the chunked path's key order, regardless of GROUP BY scheduling.
    from .source_bounds import scope_active as _coercion_scope_active

    _wide_coerce_values = "__easyicu_wide_coerce_values_"
    _wide_coerce_bad = "__easyicu_wide_coerce_non_numeric_"
    # Only the community wide tables cast their values per row.
    _wide_count_coercion = (
        db_name in {"zhejiang_eicu", "jinhua", "zigong"} and _coercion_scope_active()
    )
    if db_name in {"zhejiang_eicu", "jinhua", "zigong"}:
        source_scale = {
            "zhejiang_eicu": 24.0,
            "jinhua": 1.0 / 60.0,
            "zigong": 1.0,
        }[db_name]
        quoted_time = _duckdb_identifier(time_col)
        quoted_id = _duckdb_identifier(id_col)
        time_expression = (
            f"FLOOR(((TRY_CAST(o.{quoted_time} AS DOUBLE) * {source_scale}) "
            f"- a.intime) / {interval_hours}) * {interval_hours}"
        )
        community_where = where_clause.replace(
            f"WHERE {id_col}", f"WHERE o.{id_col}"
        )
        community_agg_parts = []
        for position, column in enumerate(value_columns):
            quoted_column = _duckdb_identifier(column)
            numeric_column = f"TRY_CAST(o.{quoted_column} AS DOUBLE)"
            if _wide_count_coercion:
                # Non-null source values that do not cast are counted in the
                # same query (B-IMPLICIT-GATE).
                community_agg_parts.append(
                    f"COUNT(o.{quoted_column}) AS {_wide_coerce_values}{position}"
                )
                community_agg_parts.append(
                    f"COUNT(o.{quoted_column}) - COUNT({numeric_column}) "
                    f"AS {_wide_coerce_bad}{position}"
                )
            bounds = (column_bounds or {}).get(column)
            if bounds:
                lower, upper = bounds
                conditions = []
                if lower is not None:
                    conditions.append(f"{numeric_column} >= {lower}")
                if upper is not None:
                    conditions.append(f"{numeric_column} <= {upper}")
                condition = " AND ".join(conditions)
                community_agg_parts.append(
                    f"{_wide_agg(f'CASE WHEN {condition} THEN {numeric_column} END')} "
                    f"AS {quoted_column}"
                )
                if conditions:
                    community_agg_parts.append(
                        f"COUNT({numeric_column}) AS {_wide_raw_prefix}{position}"
                    )
                    community_agg_parts.append(
                        f"COUNT(CASE WHEN {condition} THEN {numeric_column} END) "
                        f"AS {_wide_bounded_prefix}{position}"
                    )
            else:
                community_agg_parts.append(
                    f"{_wide_agg(numeric_column)} AS {quoted_column}"
                )
        community_agg_exprs = ", ".join(community_agg_parts)
        _wide_query_tpl = (
            "SELECT\n"
            f"    o.{quoted_id} AS {quoted_id},\n"
            f"    {time_expression} AS charttime,\n"
            f"    {community_agg_exprs}\n"
            "FROM {read_expr} o\n"
            f"JOIN read_parquet('{_duckdb_path(_consumed_clock_table(data_source, 'stays', data_source.base_path / 'stays.parquet'))}') a "
            f"ON o.{quoted_id} = a.{quoted_id}\n"
            f"{community_where}\n"
            f"GROUP BY o.{quoted_id}, {time_expression}\n"
            f"ORDER BY o.{quoted_id}, charttime\n"
        )
    else:
        _wide_query_tpl = (
            "SELECT\n"
            f"    {id_col},\n"
            f"    FLOOR({time_col} / {interval_hours * 60.0}) * {interval_hours} as charttime,\n"
            f"    {agg_exprs}\n"
            "FROM {read_expr}\n"
            f"{where_clause}\n"
            f"GROUP BY {id_col}, FLOOR({time_col} / {interval_hours * 60.0})\n"
            f"ORDER BY {id_col}, charttime\n"
        )
    _wide_read_fast = f"read_parquet({wide_list})"
    _wide_read_safe = f"read_parquet({wide_list}, union_by_name=true)"

    def _exec_wide(read_expr: str) -> pd.DataFrame:
        q = _wide_query_tpl.format(read_expr=read_expr)
        try:
            arrow_table = conn.execute(q).fetch_arrow_table()
            df_ = _arrow_to_pandas_compat(arrow_table, split_blocks=True)
            del arrow_table
            return df_
        except Exception:
            return conn.execute(q).fetchdf()

    try:
        df = _exec_wide(_wide_read_fast)
    except Exception as _wide_exc:
        # Schema actually differs across files (rare) → safe variant.
        logger.warning(
            "wide_table fast path failed (%s); falling back to union_by_name=true",
            _wide_exc,
        )
        df = _exec_wide(_wide_read_safe)
    finally:
        _window_sql.close()
        if _wide_pid_view is not None:
            try:
                conn.unregister(_wide_pid_view)
            except Exception:
                pass
    if _wide_exact:
        from .utils.exact_sum import exact_terms_to_values

        for _column in list(df.columns):
            if _column in value_columns or _column.strip('"') in value_columns:
                df[_column] = exact_terms_to_values(
                    df[_column], "mean" if duckdb_agg == "AVG" else "sum"
                )
    if _wide_count_coercion:
        from .source_bounds import record_coercion_counts

        _coerce_columns = []
        _coerce_id = id_col if id_col in df.columns else (df.columns[0] if len(df.columns) else None)
        for _position, _column in enumerate(value_columns):
            _values_col = f"{_wide_coerce_values}{_position}"
            _bad_col = f"{_wide_coerce_bad}{_position}"
            _coerce_columns += [_values_col, _bad_col]
            if _values_col not in df.columns or _coerce_id is None:
                continue
            for _concept in (column_concepts or {}).get(_column) or [_column]:
                record_coercion_counts(
                    database=db_name, concept=_concept, table=table_name, stays=patient_ids,
                    frame=df, id_column=_coerce_id, values_column=_values_col,
                    non_numeric_column=_bad_col,
                )
        df = df.drop(columns=[c for c in _coerce_columns if c in df.columns])
    if _wide_bounded:
        from .source_bounds import record_read_counts

        _diagnostic_columns = []
        _audit_id = id_col if id_col in df.columns else (df.columns[0] if len(df.columns) else None)
        for _column, _position, _bounds in _wide_bounded:
            _raw_col = f"{_wide_raw_prefix}{_position}"
            _bounded_col = f"{_wide_bounded_prefix}{_position}"
            _diagnostic_columns += [_raw_col, _bounded_col]
            if _raw_col not in df.columns or _audit_id is None:
                continue
            for _concept in (column_concepts or {}).get(_column) or [_column]:
                record_read_counts(
                    database=db_name, concept=_concept, table=table_name, stays=patient_ids,
                    frame=df, id_column=_audit_id, raw_column=_raw_col, bounded_column=_bounded_col,
                )
        df = df.drop(columns=_diagnostic_columns, errors="ignore")
    logger.info("Wide-table batch load complete: %s %s -> %d rows", table_name, value_columns, len(df))
    return df


def registered_source_config(database: str) -> DataSourceConfig:
    """Resolve a canonical database key from the active source registry."""
    from .resources import load_data_sources

    return load_data_sources().get(database)


def storage_source(
    database: str, base_path, *, publication_excluded_paths=(), enable_cache: bool = True,
) -> "ICUDataSource":
    """A data source for ``database`` at ``base_path``, to resolve validated files.

    Readers outside the table loader (outcome, cohort and filter readers)
    take their file sets from the storage policy through this source.
    """
    config = registered_source_config(database)
    if config is None:
        raise ValueError(f"Unknown database: {database}")
    return ICUDataSource(
        config=config, base_path=Path(base_path), enable_cache=enable_cache,
        publication_excluded_paths=publication_excluded_paths,
    )


# --- Public cross-package alias (thin wrapper, no logic change) ---
# Private name kept for backward compatibility; cross-package callers must
# use the public name below.
enumerate_bucket_parquet_files = _enumerate_bucket_parquet_files


__all__ = [
    "enumerate_bucket_parquet_files",
    "registered_source_config",
    "storage_source",
]


# MIMIC source quality and MIIV lab attribution share these rules across all loaders.
LAB_WINDOW_HOURS = 24
# A NULL-admission row with no ICU window within 24 h may still precede the
# subject's next ICU admission by up to the largest declared concept lookback
# (kdigo_creatinine_input, 168 h). It is attributed to that stay; concepts with
# the standard 24 h pre-ICU history drop it at their episode bound.
LAB_PRE_ICU_LOOKBACK_HOURS = 168
LAB_AUDIT_ATTR = "easyicu_miiv_lab_attribution"
LAB_OPTIONAL_COLUMNS = ("valueuom", "value", "specimen_id", "labevent_id")


def mimic_source_columns(database: str, table: str, columns, available):
    """Keep source quality/dimension fields even under minimal projection."""
    if columns is None:
        return None
    optional = []
    if database in {"mimic", "mimic_demo"} and table in {"chartevents", "outputevents"}:
        optional = ["error" if table == "chartevents" else "iserror"]
    elif database == "miiv" and table == "labevents":
        optional = list(LAB_OPTIONAL_COLUMNS)
    elif database in {"miiv", "mimic", "mimic_demo"} and table in {"inputevents", "inputevents_mv"}:
        optional = ["rateuom", "patientweight", "statusdescription", "orderid"]
    elif database in {"miiv", "mimic", "mimic_demo"} and table in {"procedureevents", "procedureevents_mv"}:
        optional = ["cancelreason"]
    by_lower = {str(c).lower(): c for c in available}
    return list(dict.fromkeys([*columns, *(by_lower[c] for c in optional if c in by_lower)]))


def mimic_disk_columns(source, path: Path, table: str, columns, *, files=None):
    """Inspect only schemas/CSV headers to retain optional MIMIC fields."""
    requested = mimic_source_columns(source.config.name, table, columns, ["error", "iserror", "rateuom", "patientweight", "statusdescription", "orderid", "cancelreason", *LAB_OPTIONAL_COLUMNS])
    if requested == columns:
        return columns
    if path.is_dir() or path.suffix.lower() in {".parquet", ".pq"}:
        if files is None:
            files = enumerate_bucket_parquet_files(path) if path.is_dir() else [path]
        available = source._get_parquet_columns_for_files(files)
    elif path.name.lower().endswith((".csv", ".csv.gz")):
        available = pd.read_csv(path, nrows=0).columns
    else:
        available = []
    return mimic_source_columns(source.config.name, table, columns, available)


def drop_mimic_chart_errors(frame: pd.DataFrame, database: str, table: str) -> pd.DataFrame:
    """Chart ERROR=1 and output ISERROR=1 are void; NULL and zero stay usable."""
    if database not in {"mimic", "mimic_demo"} or table not in {"chartevents", "outputevents"}:
        return frame
    flag = "error" if table == "chartevents" else "iserror"
    error = next((c for c in frame if str(c).lower() == flag), None)
    if error is None:
        return frame
    rejected = pd.to_numeric(frame[error], errors="coerce").eq(1).fillna(False)
    return frame.loc[~rejected].copy()


def mimic_chart_quality_sql(database: str, table: str, columns, alias="o") -> str:
    """SQL equivalent of the chart/output void rule, before aggregation."""
    if database not in {"mimic", "mimic_demo"} or table not in {"chartevents", "outputevents"}:
        return ""
    flag = "error" if table == "chartevents" else "iserror"
    error = next((c for c in columns if str(c).lower() == flag), None)
    if error is None:
        return ""
    prefix = f"{alias}." if alias else ""
    return f" AND TRY_CAST({prefix}{_duckdb_identifier(error)} AS DOUBLE) IS DISTINCT FROM 1"


@contextmanager
def _miiv_lab_admissions(source, conn, patient_ids=None, *, subjects=None):
    """Expose source admissions, including non-ICU admissions, for one lab query."""
    if subjects is None and patient_ids is not None:
        stays = source.load_table(
            "icustays", columns=["subject_id", "stay_id"],
            filters=[FilterSpec("stay_id", FilterOp.IN, patient_ids)], verbose=False,
        ).data
        subjects = stays.subject_id.dropna().unique().tolist()
    columns = ["subject_id", "hadm_id", "admittime", "dischtime"]
    admissions = source.load_table(
        "admissions", columns=columns,
        filters=None if subjects is None else [FilterSpec("subject_id", FilterOp.IN, subjects)],
        verbose=False,
    ).data
    if admissions.empty:
        # Partial/demo sources may omit admissions; no known interval restricts ED1.
        admissions = pd.DataFrame({
            column: pd.Series(dtype="int64" if column.endswith("_id") else "datetime64[ns]")
            for column in columns
        })
    conn.register("__miiv_lab_admissions", admissions)
    try:
        yield
    finally:
        conn.unregister("__miiv_lab_admissions")


def _lab_ctes(events_sql: str, stays_sql: str, time_col="charttime", value_col="valuenum") -> str:
    """One attribution policy shared by pandas sources and DuckDB aggregates.

    Admission-linked rows retain the existing forward-outtime rolling rule.
    NULL-admission rows use that same rolling rule among bounded ICU windows,
    considering every stay/admission of the subject before selecting targets.
    If charttime lies inside source admission intervals (inclusive), only
    stays of those admissions are eligible; never fall back to another
    admission when none of their ICU windows contains the row.
    Choose the first candidate outtime >= charttime, or the last candidate
    when all outtimes precede it. Overlapping windows are counted, not rejected.
    A NULL-admission row outside every such window that precedes a later ICU
    admission of the subject by at most LAB_PRE_ICU_LOOKBACK_HOURS goes to the
    earliest such stay (same admission-interval restriction). The concept
    layer's episode clip keeps it only for a declared pre-admission lookback.
    Only cross-channel duplicates are removed; equal independent events in
    one channel keep their multiplicity.
    """
    rolling_order = f"""CASE WHEN s.outtime >= e.{time_col} THEN s.outtime END ASC NULLS LAST,
                s.outtime DESC, s.stay_id"""
    return f"""
    raw_events AS (SELECT * REPLACE (TRY_CAST({time_col} AS TIMESTAMP) AS {time_col}),
        ROW_NUMBER() OVER () AS __lab_row FROM ({events_sql})),
    all_stays AS (
        SELECT DISTINCT subject_id, hadm_id, stay_id,
            TRY_CAST(intime AS TIMESTAMP) AS intime, TRY_CAST(outtime AS TIMESTAMP) AS outtime
        FROM ({stays_sql})
    ),
    null_admissions AS (
        SELECT e.__lab_row, a.hadm_id
        FROM raw_events e JOIN __miiv_lab_admissions a ON e.subject_id = a.subject_id
        WHERE e.hadm_id IS NULL AND e.{time_col} BETWEEN
            TRY_CAST(a.admittime AS TIMESTAMP) AND TRY_CAST(a.dischtime AS TIMESTAMP)
    ),
    hadm_ranked AS (
        SELECT e.*, s.stay_id, s.hadm_id AS attributed_hadm_id, s.intime, s.outtime,
            'hadm_id' AS lab_attribution_basis,
            ROW_NUMBER() OVER (PARTITION BY e.__lab_row ORDER BY {rolling_order}) AS __rank
        FROM raw_events e JOIN all_stays s
          ON e.subject_id = s.subject_id AND e.hadm_id = s.hadm_id
        WHERE e.hadm_id IS NOT NULL
    ),
    hadm_assigned AS (SELECT * EXCLUDE (__rank) FROM hadm_ranked WHERE __rank = 1),
    null_candidates AS (
        SELECT e.*, s.stay_id, s.hadm_id AS attributed_hadm_id, s.intime, s.outtime,
            'subject_id_charttime' AS lab_attribution_basis,
            COUNT(*) OVER (PARTITION BY e.__lab_row) AS __candidates,
            ROW_NUMBER() OVER (PARTITION BY e.__lab_row ORDER BY {rolling_order}) AS __rank
        FROM raw_events e JOIN all_stays s ON e.subject_id = s.subject_id
        WHERE e.hadm_id IS NULL AND e.{time_col} BETWEEN
            s.intime - INTERVAL '{LAB_WINDOW_HOURS} hours' AND s.outtime + INTERVAL '{LAB_WINDOW_HOURS} hours'
    ),
    null_assigned AS (
        SELECT n.* EXCLUDE (__candidates, __rank) FROM null_candidates n
        WHERE NOT EXISTS (SELECT 1 FROM null_admissions a WHERE a.__lab_row = n.__lab_row)
           OR EXISTS (SELECT 1 FROM null_admissions a
                      WHERE a.__lab_row = n.__lab_row AND a.hadm_id = n.attributed_hadm_id)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY n.__lab_row ORDER BY n.__rank) = 1
    ),
    null_lookback AS (
        SELECT e.*, s.stay_id, s.hadm_id AS attributed_hadm_id, s.intime, s.outtime,
            'subject_id_pre_icu_lookback' AS lab_attribution_basis
        FROM raw_events e JOIN all_stays s ON e.subject_id = s.subject_id
        WHERE e.hadm_id IS NULL
          AND e.{time_col} >= s.intime - INTERVAL '{LAB_PRE_ICU_LOOKBACK_HOURS} hours'
          AND e.{time_col} < s.intime - INTERVAL '{LAB_WINDOW_HOURS} hours'
          AND NOT EXISTS (SELECT 1 FROM null_candidates c WHERE c.__lab_row = e.__lab_row)
          AND (NOT EXISTS (SELECT 1 FROM null_admissions a WHERE a.__lab_row = e.__lab_row)
               OR EXISTS (SELECT 1 FROM null_admissions a
                          WHERE a.__lab_row = e.__lab_row AND a.hadm_id = s.hadm_id))
        QUALIFY ROW_NUMBER() OVER (PARTITION BY e.__lab_row ORDER BY s.intime, s.stay_id) = 1
    ),
    null_attributed AS (SELECT * FROM null_assigned UNION ALL BY NAME SELECT * FROM null_lookback),
    null_kept AS (
        SELECT n.* FROM null_attributed n WHERE NOT EXISTS (
            SELECT 1 FROM hadm_assigned h WHERE n.subject_id = h.subject_id AND n.stay_id = h.stay_id
              AND n.{time_col} = h.{time_col} AND n.itemid = h.itemid
              AND n.{value_col} IS NOT DISTINCT FROM h.{value_col}
              AND n.valueuom IS NOT DISTINCT FROM h.valueuom
              AND n.specimen_id IS NOT DISTINCT FROM h.specimen_id
              AND n.labevent_id IS NOT DISTINCT FROM h.labevent_id
              AND (n.{value_col} IS NOT NULL OR n.value IS NOT DISTINCT FROM h.value)
        )
    ),
    assigned AS (SELECT * FROM hadm_assigned UNION ALL BY NAME SELECT * FROM null_kept),
    lab_audit AS (
        SELECT
            (SELECT COUNT(DISTINCT __lab_row) FROM null_candidates WHERE __candidates > 1) AS __audit_ambiguous_null_hadm_rows,
            (SELECT COUNT(*) FROM raw_events WHERE hadm_id IS NULL) -
                (SELECT COUNT(DISTINCT __lab_row) FROM null_candidates) -
                (SELECT COUNT(*) FROM null_lookback) AS __audit_unmatched_null_hadm_rows,
            (SELECT COUNT(*) FROM null_lookback) AS __audit_pre_icu_lookback_null_hadm_rows,
            (SELECT COUNT(*) FROM null_attributed) - (SELECT COUNT(*) FROM null_kept) AS __audit_deduplicated_null_hadm_rows,
            (SELECT COUNT(*) FROM null_kept) AS __audit_attributed_null_hadm_rows,
            (SELECT COUNT(*) FROM hadm_assigned) AS __audit_hadm_rows,
            (SELECT COUNT(*) FROM null_candidates c JOIN null_assigned n USING (__lab_row)
                WHERE c.__rank = 1 AND c.attributed_hadm_id IS DISTINCT FROM n.attributed_hadm_id)
                AS __audit_null_hadm_rows_in_other_admission_reassigned,
            (SELECT COUNT(DISTINCT __lab_row) FROM null_candidates) - (SELECT COUNT(*) FROM null_assigned)
                AS __audit_null_hadm_rows_in_other_admission_dropped
    )"""


def _lab_query(events_sql: str, stays_sql: str, result_sql: str, time_col="charttime", value_col="valuenum",
               order_sql: str = "") -> str:
    # The audit join does not keep row order; callers name the order the other loaders return.
    return f"""WITH {_lab_ctes(events_sql, stays_sql, time_col, value_col)},
        lab_result AS ({result_sql})
        SELECT r.*, a.* FROM lab_audit a LEFT JOIN lab_result r ON TRUE {order_sql}"""


def finish_miiv_lab_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Retain audit counts even when every candidate was rejected."""
    audit_cols = [c for c in frame if c.startswith("__audit_")]
    if not audit_cols:
        return frame
    audit = {c.removeprefix("__audit_"): int(frame[c].iloc[0]) for c in audit_cols}
    audit["window_before_hours"] = audit["window_after_hours"] = LAB_WINDOW_HOURS
    audit["pre_icu_lookback_hours"] = LAB_PRE_ICU_LOOKBACK_HOURS
    frame = frame.loc[frame.stay_id.notna()].drop(columns=audit_cols).reset_index(drop=True)
    frame.attrs[LAB_AUDIT_ATTR] = audit
    logger.info("MIIV lab attribution: %s", audit)
    return frame


def miiv_lab_aggregation_sql(parquet_sql, stays_sql, itemids_sql, patient_ids, interval_hours,
                             aggregate_sql, time_col="charttime", value_col="valuenum", *, source_columns,
                             window_sql: str = "") -> str:
    subjects = ""
    targets = ""
    if patient_ids is not None:
        literals = ", ".join(_duckdb_sql_literal(x) for x in patient_ids) or "NULL"
        subjects = f" AND subject_id IN (SELECT subject_id FROM ({stays_sql}) WHERE stay_id IN ({literals}))"
        targets = f"WHERE o.stay_id IN ({literals})"
    if window_sql:
        # ``window_sql`` is an IcuWindowSql condition (" AND (...)") on the
        # assigned stay's raw hour, applied before the hour floor.
        targets = (targets or "WHERE TRUE") + window_sql
    optional = "".join(f", NULL AS {c}" for c in LAB_OPTIONAL_COLUMNS if c not in source_columns)
    events = f"SELECT *{optional} FROM read_parquet({parquet_sql}, union_by_name=true) WHERE itemid IN ({itemids_sql}){subjects} AND {value_col} IS NOT NULL"
    # Group on the ICU clock only after rolling attribution and channel deduplication.
    hour = f"FLOOR(EPOCH(o.{time_col} - o.intime) / 3600.0 / {interval_hours}) * {interval_hours}"
    result = f"""SELECT o.stay_id, {hour} AS charttime, {aggregate_sql},
        STRING_AGG(DISTINCT o.lab_attribution_basis, ',') AS lab_attribution_basis
        FROM assigned o {targets} GROUP BY o.stay_id, {hour}"""
    return _lab_query(events, stays_sql, result, time_col, value_col,
                      "ORDER BY r.stay_id NULLS LAST, r.charttime")


def attribute_miiv_labs(frame: pd.DataFrame, source, patient_ids=None) -> pd.DataFrame:
    """Map a raw MIIV lab frame; load all stays of its subjects for ambiguity."""
    if frame.empty:
        return frame.assign(stay_id=pd.Series(dtype="int64"), lab_attribution_basis=pd.Series(dtype="string"))
    subjects = frame.subject_id.dropna().unique().tolist()
    stays = source.load_table("icustays", filters=[FilterSpec("subject_id", FilterOp.IN, subjects)], verbose=False).data
    raw = frame.drop(columns=["stay_id", "intime", "outtime", "attributed_hadm_id", "lab_attribution_basis"], errors="ignore").copy()
    raw["charttime"] = pd.to_datetime(raw.charttime, errors="coerce")
    for column in LAB_OPTIONAL_COLUMNS:
        if column not in raw:
            raw[column] = None
    conn = _get_duckdb_connection()
    conn.register("__miiv_labs", raw)
    conn.register("__miiv_stays", stays)
    try:
        with _miiv_lab_admissions(source, conn, subjects=subjects):
            query = _lab_query("SELECT * FROM __miiv_labs", "SELECT * FROM __miiv_stays",
                               "SELECT * EXCLUDE (__lab_row) FROM assigned ORDER BY __lab_row",
                               order_sql="ORDER BY r.stay_id NULLS LAST, r.charttime")
            result = finish_miiv_lab_frame(conn.execute(query).fetchdf())
    finally:
        conn.unregister("__miiv_labs")
        conn.unregister("__miiv_stays")
    if patient_ids is not None:
        filters = patient_ids if isinstance(patient_ids, dict) else {"stay_id": patient_ids}
        for column, values in filters.items():
            # Keep the raw NULL hadm_id for provenance; selection uses the
            # uniquely attributed admission, just as the source-load path does.
            attributed_column = "attributed_hadm_id" if column == "hadm_id" else column
            result = result.loc[result[attributed_column].isin(values)].copy()
    result = result.drop(columns=["intime", "outtime"], errors="ignore")
    result["stay_id"] = result.stay_id.astype("int64")
    return result


def load_miiv_labs(source, columns, filters):
    """Use subject pushdown so a hadm/stay request retains NULL-hadm labs."""
    filters = list(filters or [])
    identity_filters = [f for f in filters if f.column in {"stay_id", "subject_id", "hadm_id"}]
    stay_filters = list(identity_filters)
    for spec in identity_filters:
        if spec.metadata and 'original_stay_ids' in spec.metadata:
            stay_filters.append(FilterSpec('stay_id', FilterOp.IN, spec.metadata['original_stay_ids']))
    selected = source.load_table("icustays", filters=stay_filters or None, verbose=False).data
    # The general source loader pushes down one identity filter. Intersect
    # every requested identity here before extracting subjects and stays.
    for spec in stay_filters:
        selected = spec.apply(selected)
    subjects = selected.subject_id.dropna().unique().tolist()
    requested = None if columns is None else list(dict.fromkeys([
        *columns, "subject_id", "hadm_id", "charttime", "itemid", "valuenum",
    ]))
    patient_filter = FilterSpec("subject_id", FilterOp.IN, subjects)
    item_filter = next(((f.column, set(f.value)) for f in filters if f.column == "itemid" and f.op == FilterOp.IN), None)
    with source._lock:
        preloaded = source._preloaded_tables.get("labevents")
    frame = (preloaded.copy() if preloaded is not None else source._load_raw_frame(
        "labevents", requested, patient_ids_filter=patient_filter, concept_itemid_filter=item_filter))
    frame = patient_filter.apply(frame)
    for spec in filters:
        if spec not in identity_filters:
            frame = spec.apply(frame)
    result = attribute_miiv_labs(frame, source, selected.stay_id.tolist())
    return ICUTable(result, id_columns=["stay_id"], index_column="charttime",
                    value_column="valuenum", unit_column="valueuom")
