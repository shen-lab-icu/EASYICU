"""High level concept callback implementations (R ricu callback-cncpt.R).

This module provides concept-level aggregation utilities that operate on
collections of :class:`~easyicu.table.ICUTable` objects as produced by the
concept resolver.  Each callback mirrors the behaviour of its R counterpart
well enough for the packaged concept dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple
from ..value_failures import TYPED_VALUE_FAILURES
from ..scores.urine_windows import assess_urine_windows, urine_evidence_columns
from ..scores.urine_output import DAILY_COLUMNS, daily_volume_batch as _urine24_batch, rate_daily
from .free_days import free_days_callback
from .minute_resolution import minute_resolution_requested
from .nephrotoxin_coexposure import vpt_coexposure_callback

import logging
import os
import weakref
from collections import OrderedDict

import numpy as np
import pandas as pd

# Debug mode flag - can be set to True for verbose debugging output
DEBUG_MODE = False

from ..callbacks import (
    mews_score,
    news_score,
    qsofa_score,
    sirs_score,
    sofa_cardio,
    sofa_cns,
    sofa_coag,
    sofa_liver,
    sofa_renal,
)
# SOFA-2 components: import the canonical, footnote-correct implementations from
# sofa2.py (rewritten in 82fea9e to score ECMO and accept ecmo/ecmo_indication).
# The legacy copies in callbacks.py predate that fix and lack the ecmo params,
# so the dict-driven dispatcher (which passes ecmo by keyword) would TypeError.
from ..scores.sofa2 import (
    SOFA2_COMPONENT_NAMES,
    sofa2_renal,
    sofa2_resp,
    sofa2_coag,
    sofa2_liver,
    sofa2_cardio,
    sofa2_cns,
    sofa2_cns_ascertainment,
    sofa2_cns_delirium_tx_ascertainment,
    sofa2_cns_proxy_sensitivity,
    sofa2_component_evidence,
)
from ..scores.sofa2_aggregate import sofa2_total_structurally_supported
from ..scores.sepsis import (
    delta_cummin,
    delta_min,
    delta_start,
    sep3 as sep3_detector,
    susp_inf as susp_inf_detector,
    suspected_infection_inputs,
    suspected_infection_mode,
)
from ..scores.sepsis_sofa2 import sep3_sofa2 as sep3_sofa2_detector
from ..scores import sepsis_declared as _sep3_declared
from ..scores.sepsis_sofa2 import sofa2_total_for_sepsis_delta
from ..table import ICUTable, WinTbl
from ..utils import coalesce  # 🔧 统一的 patient_ids hash 函数

logger = logging.getLogger(__name__)
_SUSP_INF_UNSUPPORTED_WARNED: set[str] = set()

from ..utils.unit_conversion import convert_vaso_rate
from ..utils.exact_sum import exact_groupby_agg, exact_groupby_sum
from ..utils.thresholds import ge, gt, le, lt
from .errors import ConceptTableReadError
from . import fractional_excretion as _FE
from .availability_signal import (
    ConceptAvailabilityRecord,
    ConceptEvaluationReason,
    ConceptEvaluationStatus,
    set_table_availability,
    table_availability,
)


def _callback_source_name(data_source: object) -> str:
    config = getattr(data_source, "config", None)
    name = getattr(config, "name", None)
    if name:
        return str(name)
    name = getattr(data_source, "name", None)
    return str(name) if name else "unknown"


def _raise_table_read_error(
    data_source: object, table: str, stage: str, exc: BaseException
) -> "ConceptTableReadError":
    return ConceptTableReadError(
        database=_callback_source_name(data_source),
        table=table,
        stage=stage,
        detail=f"{type(exc).__name__}: {exc}",
        cause=exc,
    )


def _callback_timedelta(value: object, default_hours: int) -> pd.Timedelta:
    if value is None:
        return pd.Timedelta(hours=default_hours)
    if isinstance(value, pd.Timedelta):
        return value
    if isinstance(value, (int, float)):
        return pd.Timedelta(hours=float(value))
    try:
        return pd.Timedelta(str(value))
    except (TypeError, ValueError):
        return pd.Timedelta(hours=default_hours)


def _callback_int(value: object, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _callback_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "f", "no", "n", "off"}:
        return False
    return default


def _sepsis_delta_fun(value: object) -> Callable[[pd.Series], pd.Series]:
    aliases: Dict[str, Callable[[pd.Series], pd.Series]] = {
        "delta_cummin": delta_cummin,
        "cumulative_minimum": delta_cummin,
        "cumulative_minimum_within_si_window": delta_cummin,
        "delta_start": delta_start,
        "first_observed": delta_start,
        "start_value": delta_start,
        "delta_min": delta_min,
        "sliding_minimum": delta_min,
        "windowed_minimum": delta_min,
    }
    return aliases.get(str(value or "delta_cummin").strip(), delta_cummin)

def _standardize_fio2_units(
    fio2_df: pd.DataFrame, fio2_col: str, database: str, fio2_unit=None,
) -> pd.DataFrame:
    """将FiO2标准化为百分比形式（0-100）以实现跨数据库兼容性

    The fio2 concept is declared in percent and its [21, 100] bounds apply at
    load, so a whole batch of fractions contradicts the declaration. The former
    per-database branches multiplied the *whole frame* by 100 when its max,
    median or share of values below 1 looked fractional, which is a decision
    that depends on which rows share the batch. They now refuse instead
    (``UndeclaredUnitError``). With a declared ``fio2_unit`` there is nothing
    to guess, and the caller applies the declaration. The per-row guard below
    is unchanged (lead-r13 magnitude/format sweep #6; it never fired on the
    six-database sample).

    Args:
        fio2_df: FiO2数据DataFrame
        fio2_col: FiO2列名
        database: 数据库名称
        fio2_unit: declared unit (``"fraction"``/``"percentage"``) or None

    Returns:
        标准化后的DataFrame
    """
    from ..utils.declared_units import UndeclaredUnitError, declared_fio2_unit

    if declared_fio2_unit(fio2_unit, site="concept.callbacks._standardize_fio2_units") is not None:
        return fio2_df
    if fio2_df.empty or fio2_col not in fio2_df.columns:
        return fio2_df

    # 创建副本避免修改原数据
    result_df = fio2_df.copy()

    # 获取非空的FiO2值进行分析
    fio2_values = result_df[fio2_col].dropna()

    if len(fio2_values) == 0:
        return result_df

    max_val = fio2_values.max()
    min_val = fio2_values.min()

    # 数据库特定的单位转换逻辑
    def _refuse(rule: str) -> None:
        raise UndeclaredUnitError(
            reason="fio2_unit_undeclared", quantity="fio2",
            site="concept.callbacks._standardize_fio2_units",
            detail=(
                f"{database}: {int(fio2_values.le(1.0).sum())} of {len(fio2_values)} values "
                f"are at most 1 ({rule}); the batch contradicts the declared percent unit"
            ),
        )

    if database.lower() == 'miiv':
        # MIMIC-IV: a frame of fractions used to be rescaled as a whole.
        if max_val <= 1.0 and min_val >= 0.0 and fio2_values.median() > 0.1:
            _refuse("max <= 1 and median > 0.1")
        elif max_val <= 1.5 and (fio2_values.quantile(0.95) <= 1.0) and fio2_values.median() > 0.1:
            _refuse("max <= 1.5, q95 <= 1 and median > 0.1")

    elif database.lower() == 'eicu':
        if max_val <= 1.0 and min_val >= 0.0 and fio2_values.median() > 0.1:
            _refuse("max <= 1 and median > 0.1")

    elif database.lower() == 'aumc':
        # AUMC: 特殊处理 - 已知大部分是百分比形式，只有少数itemid可能是分数
        # 检查是否存在明显的分数形式数据（如0.21, 0.4等典型的分数值）
        fraction_like_values = fio2_values[(fio2_values > 0.1) & (fio2_values < 1.0)]

        if len(fraction_like_values) > 0:
            # More than 20% fraction-like values used to rescale the whole frame.
            fraction_ratio = len(fraction_like_values) / len(fio2_values)
            if fraction_ratio > 0.2:
                _refuse(f"{fraction_ratio:.0%} of values in (0.1, 1)")
            else:
                # 否则只转换明显是分数的值，保留已经是百分比的值
                mask = (result_df[fio2_col] > 0.1) & (result_df[fio2_col] < 1.0)
                result_df.loc[mask, fio2_col] = result_df.loc[mask, fio2_col] * 100
                logger.debug(f"AUMC FiO2选择性转换：{mask.sum()}个值从分数转为百分比")

        # 特殊处理：将可疑的0值和异常值设为NaN，让后续逻辑处理
        # AUMC中0.0通常表示缺失值而不是真实的FiO2值
        zero_mask = result_df[fio2_col] == 0.0
        if zero_mask.sum() > 0:
            result_df.loc[zero_mask, fio2_col] = float('nan')
            logger.debug(f"AUMC FiO2: 将{zero_mask.sum()}个0值设为NaN")

    # 通用生理范围守卫 (2026-07): 对所有数据库统一处理 —— 先把残留的分数(0.15-1.0]
    # 逐行转成百分比，再把 [21,100] 之外的值设为 NaN。修复 sic/hirid 无专属分支、
    # 以及 aumc>100、负值、1.1e6 等垃圾值（此前 176-约180 行仅 log warning 未清洗）。
    _col = result_df[fio2_col]
    result_df[fio2_col] = _col.mask((_col > 0.15) & (_col <= 1.0), _col * 100.0)
    _col = result_df[fio2_col]
    result_df.loc[(_col < 21) | (_col > 100), fio2_col] = float('nan')

    # 验证转换后的值在合理范围内（0-100）
    converted_values = result_df[fio2_col].dropna()
    if len(converted_values) > 0:
        conv_max = converted_values.max()
        conv_min = converted_values.min()

        # 如果转换后的值超出合理范围，发出警告
        if conv_max > 100 or conv_min < 0:
            logger.warning(f"数据库 {database} FiO2值超出合理范围 [0,100]: min={conv_min}, max={conv_max}")

        # 记录转换信息
        if max_val <= 1.0:
            logger.info(f"数据库 {database} FiO2单位已标准化为百分比形式")

    return result_df

def _safe_group_apply(grouped, func):
    """Compatibility helper for pandas include_groups default change."""
    try:
        # pandas 2.1+: use include_groups=False (group keys excluded from func input)
        # pandas 3.0: include_groups=True removed entirely; False is correct
        return grouped.apply(func)
    except TypeError:  # pandas < 2.1 doesn't have include_groups at all
        return grouped.apply(func)

# Helper functions to unify WinTbl and ICUTable attribute access
def _get_id_columns(table):
    """Get ID columns from either WinTbl (id_vars) or ICUTable (id_columns)."""
    return list(table.id_vars if isinstance(table, WinTbl) else table.id_columns)

def _get_index_column(table):
    """Get index column from either WinTbl (index_var) or ICUTable (index_column)."""
    return table.index_var if isinstance(table, WinTbl) else table.index_column

def _coerce_hour_scalar(value) -> float:
    """Convert timestamps/timedeltas/numeric offsets to floating hour units."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, pd.Timestamp):
        ts = value.tz_localize(None) if getattr(value, "tzinfo", None) else value
        return ts.value / 3_600_000_000_000
    if isinstance(value, (np.datetime64,)):
        ts = pd.Timestamp(value)
        ts = ts.tz_localize(None) if getattr(ts, "tzinfo", None) else ts
        return ts.value / 3_600_000_000_000
    if isinstance(value, pd.Timedelta):
        return value.total_seconds() / 3600.0
    if isinstance(value, np.timedelta64):
        return pd.to_timedelta(value).total_seconds() / 3600.0
    if isinstance(value, str):
        ts = pd.to_datetime(value, errors="coerce")
        if pd.notna(ts):
            ts = ts.tz_localize(None) if getattr(ts, "tzinfo", None) else ts
            return ts.value / 3_600_000_000_000
        td = pd.to_timedelta(value, errors="coerce")
        if pd.notna(td):
            return td.total_seconds() / 3600.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

def _coerce_duration_hours(value) -> float:
    """Convert duration column to floating hour units."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, pd.Timedelta):
        return value.total_seconds() / 3600.0
    if isinstance(value, np.timedelta64):
        return pd.to_timedelta(value).total_seconds() / 3600.0
    if isinstance(value, str):
        td = pd.to_timedelta(value, errors="coerce")
        if pd.notna(td):
            return td.total_seconds() / 3600.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

# Stay-window limits cache keyed by data_source identity. The previous
# `id(data_source)` key could collide after garbage collection (id reuse)
# and grew without bound. Prefer a WeakKeyDictionary so entries vanish with
# their owner; objects that cannot be weak-referenced fall back to a bounded
# FIFO dict (capacity 512). Use invalidate_stay_limit_cache() for explicit
# invalidation. `_STAY_LIMIT_CACHE` is retained as the bounded fallback for
# backward compatibility.
_STAY_LIMIT_CACHE: "OrderedDict[int, pd.DataFrame]" = OrderedDict()
_STAY_LIMIT_CACHE_MAX = 512
_STAY_LIMIT_CACHE_WEAK: "weakref.WeakKeyDictionary[object, pd.DataFrame]" = (
    weakref.WeakKeyDictionary()
)


def _get_cached_stay_limits(data_source: object) -> Optional[pd.DataFrame]:
    try:
        cached = _STAY_LIMIT_CACHE_WEAK.get(data_source)  # type: ignore[arg-type]
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    try:
        return _STAY_LIMIT_CACHE.get(id(data_source))
    except Exception:
        return None


def _set_cached_stay_limits(data_source: object, limits: pd.DataFrame) -> None:
    try:
        _STAY_LIMIT_CACHE_WEAK[data_source] = limits  # type: ignore[index]
        return
    except TypeError:
        pass
    # Fallback for non-weak-referenceable / unhashable owners: bounded FIFO.
    _STAY_LIMIT_CACHE[id(data_source)] = limits
    while len(_STAY_LIMIT_CACHE) > _STAY_LIMIT_CACHE_MAX:
        _STAY_LIMIT_CACHE.popitem(last=False)


def invalidate_stay_limit_cache(data_source: object | None = None) -> None:
    """Explicitly invalidate cached stay-window limits.

    Args:
        data_source: When given, drop only that owner's entry; otherwise
            clear the entire cache (both weak and fallback stores).
    """
    if data_source is None:
        _STAY_LIMIT_CACHE_WEAK.clear()
        _STAY_LIMIT_CACHE.clear()
        return
    try:
        _STAY_LIMIT_CACHE_WEAK.pop(data_source, None)  # type: ignore[arg-type]
    except TypeError:
        pass
    try:
        _STAY_LIMIT_CACHE.pop(id(data_source), None)
    except Exception:
        pass

def _normalize_patient_ids(patient_ids, column: str) -> Optional[List[object]]:
    """Resolve the list of patient ids matching the requested id column."""
    if patient_ids is None:
        return None
    if isinstance(patient_ids, dict):
        for key in (column, f"{column}_id", column.replace("_id", "")):
            if key in patient_ids and patient_ids[key] is not None:
                values = patient_ids[key]
                break
        else:
            return None
    else:
        values = patient_ids
    if values is None:
        return None
    if isinstance(values, (pd.Series, np.ndarray)):
        values = values.tolist()
    normalized = []
    for value in values:
        try:
            normalized.append(int(value))
        except (TypeError, ValueError):
            continue
    return normalized or None

def _build_stay_window_limits(ctx: "ConceptCallbackContext", id_columns: List[str]) -> Optional[pd.DataFrame]:
    """Compute per-stay start/end offsets (hours) using admission windows."""
    if not id_columns:
        return None
    primary_id = id_columns[0]
    if primary_id != "stay_id":
        return None
    data_source = getattr(ctx, "data_source", None)
    if data_source is None:
        return None
    cached = _get_cached_stay_limits(data_source)
    if cached is not None:
        return cached
    try:
        icu_tbl = data_source.load_table(
            "icustays",
            columns=["stay_id", "hadm_id", "subject_id", "intime", "outtime"],
            verbose=False,
        )
    except (FileNotFoundError, KeyError):
        return None
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as exc:
        raise _raise_table_read_error(
            data_source, "icustays", "stay_window_limits", exc
        ) from exc
    icu_df = getattr(icu_tbl, "data", icu_tbl)
    if icu_df is None or icu_df.empty or "hadm_id" not in icu_df.columns:
        return None
    try:
        adm_tbl = data_source.load_table(
            "admissions",
            columns=["hadm_id", "admittime", "dischtime", "deathtime"],
            verbose=False,
        )
    except (FileNotFoundError, KeyError):
        return None
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as exc:
        raise _raise_table_read_error(
            data_source, "admissions", "stay_window_limits", exc
        ) from exc
    adm_df = getattr(adm_tbl, "data", adm_tbl)
    if adm_df is None or adm_df.empty:
        return None
    try:
        pat_tbl = data_source.load_table(
            "patients", columns=["subject_id", "dod", "anchor_age", "anchor_year"], verbose=False
        )
    except (FileNotFoundError, KeyError):
        pat_tbl = None
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as exc:
        raise _raise_table_read_error(
            data_source, "patients", "stay_window_limits", exc
        ) from exc
    pat_df = getattr(pat_tbl, "data", pat_tbl) if pat_tbl is not None else None
    icu = icu_df
    patient_filter = _normalize_patient_ids(ctx.patient_ids, primary_id)
    if patient_filter:
        icu = icu[icu["stay_id"].isin(patient_filter)].copy()
    adm = adm_df
    icu["intime"] = pd.to_datetime(icu["intime"], errors="coerce").dt.tz_localize(None)
    icu["outtime"] = pd.to_datetime(icu.get("outtime"), errors="coerce").dt.tz_localize(None)
    adm["admittime"] = pd.to_datetime(adm["admittime"], errors="coerce").dt.tz_localize(None)
    adm["dischtime"] = pd.to_datetime(adm["dischtime"], errors="coerce").dt.tz_localize(None)
    for extra_col in ("deathtime",):
        if extra_col in adm.columns:
            adm[extra_col] = pd.to_datetime(adm[extra_col], errors="coerce").dt.tz_localize(None)
    if pat_df is not None and not pat_df.empty and "subject_id" in icu.columns:
        pat = pat_df
        for col in ("dod",):
            if col in pat.columns:
                pat = pat.copy()  # Only copy when modifying
                pat[col] = pd.to_datetime(pat[col], errors="coerce").dt.tz_localize(None)
                break  # Only need to copy once
        merged = icu.merge(adm, on="hadm_id", how="left", suffixes=("", "_adm"))
        merged = merged.merge(pat, on="subject_id", how="left", suffixes=("", "_pat"))
    else:
        merged = icu.merge(adm, on="hadm_id", how="left", suffixes=("", "_adm"))
    merged = merged.dropna(subset=["stay_id", "intime"])
    if merged.empty:
        return None
    merged["admittime"] = merged["admittime"].fillna(merged["intime"])
    if "outtime" in merged.columns:
        merged["dischtime"] = merged["dischtime"].fillna(merged["outtime"])
    else:
        merged["dischtime"] = merged["dischtime"].fillna(merged["admittime"])
    # Incorporate additional clinical timestamps to better match ricu stay windows.
    start_candidates = [
        merged.get(col)
        for col in ("admittime", "intime")
        if col in merged.columns
    ]
    end_candidates = [
        merged.get(col)
        for col in ("dischtime", "deathtime", "outtime", "dod")
        if col in merged.columns
    ]
    if start_candidates:
        start_time = pd.concat(start_candidates, axis=1).min(axis=1)
    else:
        start_time = merged["intime"]
    if end_candidates:
        end_time = pd.concat(end_candidates, axis=1).max(axis=1)
    else:
        end_time = merged.get("outtime", merged["intime"])

    invalid_mask = start_time.notna() & end_time.notna() & (end_time < start_time)
    if invalid_mask.any():
        end_time = end_time.where(~invalid_mask, start_time)

    start_hours = (start_time - merged["intime"]).dt.total_seconds() / 3600.0
    end_hours = (end_time - merged["intime"]).dt.total_seconds() / 3600.0
    limits = merged.loc[:, ["stay_id"]].copy()
    limits["start"] = start_hours
    limits["end"] = end_hours
    limits = limits.replace([np.inf, -np.inf], np.nan).dropna(subset=["start", "end"])
    _set_cached_stay_limits(data_source, limits)
    return limits

class ScoreGridUndeclaredError(ValueError):
    """A score callback was run without a declared grid interval."""


def _score_grid_and_window(
    observed_interval: Optional[pd.Timedelta],
    ctx: "ConceptCallbackContext",
    win_length: pd.Timedelta,
) -> Tuple[pd.Timedelta, pd.Timedelta]:
    """Grid interval and ``slide`` lookback for a 24-hour worst-value score.

    The grid is the requested interval (``ctx.interval``). The observed row
    spacing is never used: its median depended on which stays shared the
    batch (lead-r13 magnitude-inference sweep, #12), so a missing request
    interval raises :class:`ScoreGridUndeclaredError`.  ``slide(before=b)`` is
    closed at both ends, so a 24-hour window on an hourly grid takes
    ``before = 24 h - 1 h`` (24 cells, as mimic-code's 23 PRECEDING) rather
    than 25 (2026-11-04 extraction audit round 4, R4-009/R4-064).
    """
    if ctx.kwargs.get("explicit_wins") is not None:
        raise NotImplementedError(
            "explicit_wins is not supported by the SOFA callbacks; only the "
            "continuous 24-hour window is implemented (audit round 4, R4-101)"
        )
    del observed_interval  # kept in the signature; never consulted
    interval = ctx.interval
    if interval is None:
        raise ScoreGridUndeclaredError(
            "a 24-hour score needs the requested grid interval (ctx.interval); "
            "it is never inferred from the observed row spacing"
        )
    interval = pd.Timedelta(interval)
    if interval <= pd.Timedelta(0):
        raise ScoreGridUndeclaredError(f"score grid interval must be positive, got {interval}")
    before = win_length - interval if win_length >= interval else win_length
    return interval, before


def _compose_fill_limits(
    data: pd.DataFrame,
    id_columns: List[str],
    index_column: str,
    ctx: "ConceptCallbackContext",
    expand_forward: bool = False,
) -> Optional[pd.DataFrame]:
    """Build fill_gaps limits matching ricu's collapse(x) behavior.

    Returns the observed data range (min/max per ID) without expansion.
    This matches R ricu's collapse() function which simply computes:
    - start = min(index_var) per ID
    - end = max(index_var) per ID

    Args:
        expand_forward: Deprecated, kept for compatibility. Should always be False.
                       R ricu's collapse() does NOT expand the time range.
    """
    if not id_columns or index_column not in data.columns:
        return None
    observed = (
        data.dropna(subset=[index_column])
        .groupby(id_columns, dropna=False)[index_column]
        .agg(["min", "max"])
        .reset_index()
        .rename(columns={"min": "start", "max": "end"})
    )
    if observed.empty:
        return None
    
    # R ricu's collapse() simply returns min/max without any expansion
    # Do NOT expand end time - this was a bug that caused AUMC sofa to generate
    # millions of extra rows (e.g., patient 14 with admittedat=57961 hours 
    # would generate rows from 0 to 115890 instead of just 57911 to 57979)
    
    return observed[id_columns + ["start", "end"]]

def _expand_win_table_to_interval(
    win_tbl: WinTbl,
    *,
    interval: Optional[pd.Timedelta],
    value_column: str,
    target_index: Optional[str] = None,
    fill_value: Optional[object] = True,
) -> ICUTable:
    """
    Expand a WinTbl into an hourly ICUTable to simplify downstream merges.

    Args:
        win_tbl: Source window table to expand.
        interval: Desired sampling interval (defaults to 1 hour).
        value_column: Column to use as indicator/value in the expanded rows.
        target_index: Optional output index column name (defaults to win_tbl.index_var).
        fill_value: Value to emit when the window table does not store explicit values.
    """
    if not isinstance(win_tbl, WinTbl):
        return win_tbl

    interval = interval or pd.Timedelta(hours=1)
    interval_hours = max(interval.total_seconds() / 3600.0, 1e-6)

    idx_col = win_tbl.index_var or target_index or "time"
    dur_col = win_tbl.dur_var
    id_columns = list(win_tbl.id_vars)
    out_index = target_index or idx_col

    if dur_col is None or dur_col not in win_tbl.data.columns:
        raise ValueError("Cannot expand WinTbl without a duration column")

    data = win_tbl.data.copy()

    # 🚀 向量化展开 — 替代 iterrows 循环，50-100x 加速
    starts_raw = data[idx_col].apply(_coerce_hour_scalar).values
    durs_raw = data[dur_col].apply(_coerce_duration_hours).values
    
    # Filter valid rows
    valid_mask = ~np.isnan(starts_raw) & ~np.isnan(durs_raw) & (durs_raw > 0)
    if not valid_mask.any():
        cols = id_columns + [out_index, value_column]
        return _as_icutbl(
            pd.DataFrame(columns=cols),
            id_columns=id_columns,
            index_column=out_index,
            value_column=value_column,
        )
    
    starts = starts_raw[valid_mask]
    durs = durs_raw[valid_mask]
    ends = starts + durs
    
    # Compute aligned start times and number of points per row
    aligned_starts = np.floor(starts / interval_hours) * interval_hours
    n_points = np.maximum(1, np.ceil((ends - aligned_starts) / interval_hours).astype(int))
    total_points = n_points.sum()
    
    # Pre-allocate and fill time array
    expanded_times = np.empty(total_points, dtype=np.float64)
    row_indices = np.empty(total_points, dtype=np.intp)
    pos = 0
    valid_indices = np.where(valid_mask)[0]
    for i in range(len(starts)):
        n = n_points[i]
        times = aligned_starts[i] + np.arange(n) * interval_hours
        expanded_times[pos:pos+n] = times
        row_indices[pos:pos+n] = valid_indices[i]
        pos += n
    expanded_times = expanded_times[:pos]
    row_indices = row_indices[:pos]
    
    # Build result DataFrame using numpy repeat (vectorized)
    result_dict = {}
    for col in id_columns:
        if col in data.columns:
            result_dict[col] = data[col].values[row_indices]
    result_dict[out_index] = expanded_times
    if value_column in data.columns:
        result_dict[value_column] = data[value_column].values[row_indices]
    else:
        result_dict[value_column] = fill_value
    
    expanded = pd.DataFrame(result_dict)
    expanded = expanded.drop_duplicates()
    expanded = expanded.sort_values(id_columns + [out_index])
    return _as_icutbl(
        expanded.reset_index(drop=True),
        id_columns=id_columns,
        index_column=out_index,
        value_column=value_column,
    )

def _get_numeric_series(
    data: pd.DataFrame,
    column: str,
    *,
    index: Optional[pd.Index] = None,
    default: Optional[float] = np.nan,
) -> pd.Series:
    """
    Fetch a column from ``data`` as a numeric Series, tolerating scalars or missing values.

    R ricu callbacks frequently expect Series inputs even when some components are
    absent.  When a column is missing (or when pandas returns a scalar because the
    merge dropped to a Series), we create a new Series filled with ``default`` so
    downstream score functions can safely operate on aligned indices.
    """
    if column in data.columns:
        raw = data[column]
    else:
        raw = default

    if isinstance(raw, pd.DataFrame):
        raw = raw.iloc[:, 0]

    if isinstance(raw, pd.Series):
        series = raw
    else:
        fill_index = index if index is not None else data.index
        series = pd.Series(default, index=fill_index, dtype=float)

    return pd.to_numeric(series, errors="coerce")

CallbackFn = Callable[[Dict[str, ICUTable], "ConceptCallbackContext"], ICUTable]

@dataclass
class ConceptCallbackContext:
    """Context passed to concept-level callbacks."""

    concept_name: str
    target: Optional[str]
    interval: Optional[pd.Timedelta]
    resolver: "ConceptResolverProtocol"
    data_source: "ICUDataSourceProtocol"
    patient_ids: Optional[Iterable[object]]
    kwargs: Optional[Dict] = None  # Additional parameters for callbacks
    component_interval: Optional[pd.Timedelta] = None
    component_time_unit: str = "h"
    
    def __post_init__(self):
        """Initialize kwargs as empty dict if None."""
        if self.kwargs is None:
            self.kwargs = {}

class ConceptResolverProtocol:
    """Protocol subset used from :class:`~easyicu.concept.ConceptResolver`."""

    def load_concepts(  # pragma: no cover - runtime typing only
        self,
        concept_names: Iterable[str],
        data_source: "ICUDataSourceProtocol",
        *,
        merge: bool = True,
        aggregate: Optional[Mapping[str, object]] = None,
        patient_ids: Optional[Iterable[object]] = None,
    ):
        raise NotImplementedError

class ICUDataSourceProtocol:
    """Protocol subset for :class:`~easyicu.datasource.ICUDataSource`."""

    config: object


def _empty_icutbl(ctx: ConceptCallbackContext) -> ICUTable:
    """Create an empty ICUTable with proper column structure from context.
    
    This is used when callbacks receive empty or missing input data but need
    to return a valid ICUTable structure.
    
    Args:
        ctx: Callback context containing data source configuration
    
    Returns:
        Empty ICUTable with appropriate ID columns
    """
    # Get default ID column from data source config
    id_col = 'stay_id'
    if hasattr(ctx.data_source, 'config') and hasattr(ctx.data_source.config, 'name'):
        db_name = ctx.data_source.config.name
        if db_name in ['eicu', 'eicu_demo']:
            id_col = 'patientunitstayid'
        elif db_name == 'aumc':
            id_col = 'admissionid'
        elif db_name == 'hirid':
            id_col = 'patientid'
        elif db_name == 'mimic':
            id_col = 'icustay_id'
        elif db_name == 'sic':
            id_col = 'CaseID'
    
    empty_df = pd.DataFrame(columns=[id_col, 'charttime', ctx.concept_name])
    return ICUTable(
        data=empty_df,
        id_columns=[id_col],
        index_column='charttime',
        value_column=ctx.concept_name,
    )


def _load_concept_for_callback(ctx: ConceptCallbackContext, concept_name: str) -> Optional[pd.DataFrame]:
    """Load a concept within a callback context.
    
    This is used when callbacks need to load additional concepts (e.g., weight for BMI).
    
    Args:
        ctx: Callback context with resolver access
        concept_name: Name of the concept to load
    
    Returns:
        DataFrame with the loaded concept data, or None if not available
    """
    try:
        if hasattr(ctx.resolver, 'load_concepts'):
            result = ctx.resolver.load_concepts(
                [concept_name],
                ctx.data_source,
                merge=True,
                patient_ids=ctx.patient_ids,
            )
            if isinstance(result, dict) and concept_name in result:
                table = result[concept_name]
                return table.df if hasattr(table, 'df') else table
            elif hasattr(result, 'df'):
                return result.df
            elif isinstance(result, pd.DataFrame):
                return result
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as e:
        raise RuntimeError(
            f"callback_concept_load_failed: {concept_name} ({type(e).__name__}: {e})"
        ) from e
    return None


def _load_id_mapping_table(ctx: ConceptCallbackContext, from_col: str, to_col: str) -> Optional[pd.DataFrame]:
    """
    Load ID mapping table (e.g., icustays) for converting between ID types.
    
    This replicates R ricu's change_id() functionality which uses mapping tables
    to convert between different ID hierarchies (e.g., hadm_id ↔ stay_id).
    
    Args:
        ctx: Callback context with data source access
        from_col: Source ID column name (e.g., 'hadm_id', 'subject_id')
        to_col: Target ID column name (e.g., 'stay_id')
    
    Returns:
        DataFrame with columns [from_col, to_col] and optionally 'subject_id'
    """
    try:
        # eICU doesn't use icustays table, skip for eICU databases
        db_name = ctx.data_source.config.name if hasattr(ctx.data_source, 'config') and hasattr(ctx.data_source.config, 'name') else ''
        if db_name in ['eicu', 'eicu_demo']:
            # eICU uses patientunitstayid as the primary ID, no mapping needed
            return None
        
        # Load icustays table which contains the mapping for MIMIC datasets
        # This works for MIMIC-III/IV, other databases may use different mapping tables
        # Build list of columns, avoiding duplicates
        cols_to_load = list(set([from_col, to_col]))  # Remove duplicates first
        # Add subject_id if it's not already in the list
        if 'subject_id' not in cols_to_load:
            cols_to_load.append('subject_id')
        
        # Load full icustays table without filtering
        # (filtering by patient_ids is complex since we don't know if they are 
        # subject_id, stay_id, or hadm_id - easier to load all and filter later)
        icustays_tbl = ctx.data_source.load_table(
            'icustays', 
            columns=cols_to_load, 
            filters=None,  # No filters - load all rows
            verbose=False
        )
        
        if icustays_tbl and not icustays_tbl.data.empty:
            # Keep only needed columns and drop duplicates
            needed_cols = [col for col in cols_to_load if col in icustays_tbl.data.columns]
            if from_col in needed_cols and to_col in needed_cols:
                mapping = icustays_tbl.data[needed_cols].drop_duplicates()
                # Debug logging
                if os.environ.get('DEBUG'):
                    logger.debug(f"ID映射加载成功: {from_col} → {to_col}, {len(mapping)} 行")
                return mapping
        else:
            if os.environ.get('DEBUG'):
                logger.warning("icustays 表为空或未加载")
    except (FileNotFoundError, KeyError):
        return None
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as e:
        # Read failure (not absence): fail loudly with source identity so a
        # corrupt/unreadable mapping table never masquerades as "no mapping".
        if os.environ.get('DEBUG'):
            import traceback
            logger.warning(f"无法加载 icustays 进行 ID 转换 ({from_col} → {to_col}): {e}")
            traceback.print_exc()
        raise _raise_table_read_error(
            ctx.data_source, "icustays", "id_mapping", e
        ) from e
    return None

def _convert_id_column(
    data: pd.DataFrame,
    from_col: str,
    to_col: str,
    mapping: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert data from one ID column type to another using a mapping table.
    
    Replicates R ricu's change_id() / upgrade_id() / downgrade_id() functions.
    
    Args:
        data: DataFrame with from_col
        from_col: Current ID column name
        to_col: Target ID column name  
        mapping: Mapping table with both from_col and to_col
        
    Returns:
        DataFrame with from_col replaced by to_col
    """
    if from_col not in data.columns:
        return data
    
    if to_col in data.columns and from_col != to_col:
        # Already has target column, just remove old one
        return data.drop(columns=[from_col])
    
    # Merge with mapping to get target ID
    result = data.merge(
        mapping[[from_col, to_col]].drop_duplicates(),
        on=from_col,
        how='left'
    )
    
    # Remove the old ID column
    if from_col in result.columns and from_col != to_col:
        result = result.drop(columns=[from_col])
    
    return result

def _assert_shared_schema(
    tables: Dict[str, ICUTable], 
    ctx: Optional[ConceptCallbackContext] = None,
    convert_ids: bool = True
) -> tuple[list[str], Optional[str], Dict[str, ICUTable]]:
    """
    Validate that all input tables share identical identifier metadata.
    
    If convert_ids=True and ctx is provided, will attempt to convert mismatched
    ID columns using mapping tables (replicating R ricu's change_id behavior).
    
    Args:
        tables: Dictionary of concept component tables
        ctx: Callback context (required for ID conversion)
        convert_ids: Whether to attempt automatic ID conversion
        
    Returns:
        Tuple of (id_columns, index_column, converted_tables)
    """
    if not tables:
        raise ValueError("No tables supplied to concept callback")

    id_columns: Optional[list[str]] = None
    index_column: Optional[str] = None
    index_columns_found = set()
    
    # Collect all unique ID column sets
    id_column_sets = {}
    for name, table in tables.items():
        # Use helper function to support both WinTbl and ICUTable
        ids = _get_id_columns(table)
        idx = _get_index_column(table)
        id_column_sets[name] = ids
        
        if id_columns is None:
            id_columns = ids
        
        if idx:
            index_columns_found.add(idx)
        
        if index_column is None:
            index_column = idx
    
    # Normalize ID columns for case-insensitive comparison (SICdb uses CaseID vs caseid)
    def normalize_id_cols(ids):
        if not ids:
            return []
        return [col.lower() for col in ids]
    
    # Check if ID conversion is needed (case-insensitive)
    ref_normalized = normalize_id_cols(id_columns)
    needs_conversion = not all(normalize_id_cols(ids) == ref_normalized for ids in id_column_sets.values())
    
    converted_tables = dict(tables)  # Initialize copy for potential modifications
    
    # If difference is only case, normalize all tables to use the same case
    if needs_conversion:
        # Check if the difference is only case
        all_normalized = set()
        for ids in id_column_sets.values():
            all_normalized.update(normalize_id_cols(ids))
        
        # If all normalized IDs are the same, it's just a case issue
        if len(all_normalized) == 1 or (len(all_normalized) == 0 and len(id_column_sets) == 0):
            # Standardize to the first table's ID column case
            target_id_col = id_columns[0] if id_columns else None
            if target_id_col:
                for name, table in list(tables.items()):
                    table_ids = _get_id_columns(table)
                    if table_ids and table_ids[0].lower() == target_id_col.lower() and table_ids[0] != target_id_col:
                        # Rename the column to match the target case
                        data = table.data if hasattr(table, 'data') else table.df
                        if table_ids[0] in data.columns:
                            data = data.rename(columns={table_ids[0]: target_id_col})
                            converted_tables[name] = ICUTable(
                                data=data,
                                id_columns=[target_id_col],
                                index_column=table.index_column,
                                value_column=table.value_column,
                                unit_column=table.unit_column,
                            )
                # Update id_columns to the normalized form
                id_columns = [target_id_col]
                needs_conversion = False  # Case normalized, no real conversion needed
    
    if needs_conversion and convert_ids and ctx is not None:
        # Try to convert all tables to the common target ID (prefer stay_id/icustay_id for ICU data)
        # This replicates R ricu's automatic ID conversion in collect_dots()
        
        # Determine all ID types present
        all_id_types = set()
        for ids in id_column_sets.values():
            all_id_types.update(ids)
        
        # Determine target ID column based on database and available types
        # MIMIC-III uses icustay_id, MIMIC-IV uses stay_id
        if 'icustay_id' in all_id_types:
            target_id_col = 'icustay_id'
        elif 'stay_id' in all_id_types:
            target_id_col = 'stay_id'
        else:
            target_id_col = id_columns[0] if id_columns else 'stay_id'
        
        # Handle hadm_id ↔ icustay_id conversion (MIMIC-III)
        if 'hadm_id' in all_id_types and 'icustay_id' in all_id_types:
            # Prefer icustay_id as target (ICU-level granularity)
            target_id_col = 'icustay_id'
            mapping = _load_id_mapping_table(ctx, 'hadm_id', 'icustay_id')
            
            if mapping is not None:
                if os.environ.get('DEBUG'):
                    logger.debug(f"ID映射表加载成功: hadm_id → icustay_id, {len(mapping)} 行")
                
                # Convert tables with hadm_id to icustay_id
                tables_to_remove = []
                for name, table in list(tables.items()):
                    if 'hadm_id' in table.id_columns and 'icustay_id' not in table.id_columns:
                        if os.environ.get('DEBUG'):
                            logger.debug(f"转换表 '{name}': hadm_id → icustay_id")
                        converted_data = _convert_id_column(
                            table.data.copy(),
                            'hadm_id',
                            'icustay_id',
                            mapping
                        )
                        
                        if converted_data.empty:
                            tables_to_remove.append(name)
                            continue
                        
                        converted_tables[name] = ICUTable(
                            data=converted_data,
                            id_columns=['icustay_id'],
                            index_column=table.index_column,
                            value_column=table.value_column,
                            unit_column=table.unit_column,
                        )
                
                for name in tables_to_remove:
                    if name in tables:
                        del tables[name]
                    if name in converted_tables:
                        del converted_tables[name]
                id_columns = ['icustay_id']
        
        # Handle hadm_id ↔ stay_id conversion (MIMIC-IV)
        elif 'hadm_id' in all_id_types and 'stay_id' in all_id_types:
            # Prefer stay_id as target (ICU-level granularity)
            target_id_col = 'stay_id'
            mapping = _load_id_mapping_table(ctx, 'hadm_id', 'stay_id')
            
            if mapping is not None:
                if os.environ.get('DEBUG'):
                    logger.debug(f"ID映射表加载成功: hadm_id → stay_id, {len(mapping)} 行")
                
                # Convert tables with hadm_id to stay_id
                tables_to_remove = []  # Track empty tables to remove
                for name, table in list(tables.items()):
                    if 'hadm_id' in table.id_columns and 'stay_id' not in table.id_columns:
                        if os.environ.get('DEBUG'):
                            logger.debug(f"转换表 '{name}': hadm_id → stay_id")
                        converted_data = _convert_id_column(
                            table.data.copy(),
                            'hadm_id',
                            'stay_id',
                            mapping
                        )
                        if os.environ.get('DEBUG'):
                            print(f"      转换后: {len(converted_data)} 行")
                        
                        # 如果转换后数据为空，标记要移除这个表（而不是报错）
                        if converted_data.empty:
                            if os.environ.get('DEBUG'):
                                logger.warning(f"跳过空表 '{name}'（ID 转换后无匹配数据）")
                            # 标记要从原始tables中移除
                            tables_to_remove.append(name)
                            continue
                        
                        # Update table with converted data
                        converted_tables[name] = ICUTable(
                            data=converted_data,
                            id_columns=['stay_id'],
                            index_column=table.index_column,
                            value_column=table.value_column,
                            unit_column=table.unit_column,
                        )
                
                # Remove empty tables from original tables dict
                for name in tables_to_remove:
                    if name in tables:
                        del tables[name]
                    if name in converted_tables:
                        del converted_tables[name]
                # Update id_columns to reflect conversion
                id_columns = ['stay_id']
            else:
                if os.environ.get('DEBUG'):
                    logger.warning("ID映射表加载失败: hadm_id → stay_id")
        
        # Handle subject_id ↔ stay_id conversion
        if 'subject_id' in all_id_types and 'stay_id' in all_id_types:
            # Prefer stay_id as target (ICU-level granularity, more specific)
            target_id_col = 'stay_id'
            mapping = _load_id_mapping_table(ctx, 'subject_id', 'stay_id')
            
            if mapping is not None:
                # Convert tables with subject_id (but not stay_id) to stay_id
                tables_to_remove = []  # Track empty tables to remove
                for name, table in list(tables.items()):
                    if 'subject_id' in table.id_columns and 'stay_id' not in table.id_columns:
                        if os.environ.get('DEBUG'):
                            logger.debug(f"转换表 '{name}': subject_id → stay_id")
                        converted_data = _convert_id_column(
                            table.data.copy(),
                            'subject_id',
                            'stay_id',
                            mapping
                        )
                        if os.environ.get('DEBUG'):
                            print(f"      转换后: {len(converted_data)} 行")
                        
                        # 如果转换后数据为空，标记要移除这个表（而不是报错）
                        if converted_data.empty:
                            if os.environ.get('DEBUG'):
                                logger.warning(f"跳过空表 '{name}'（ID 转换后无匹配数据）")
                            # 标记要从原始tables中移除
                            tables_to_remove.append(name)
                            continue
                        
                        # Update table with converted data
                        converted_tables[name] = ICUTable(
                            data=converted_data,
                            id_columns=['stay_id'],
                            index_column=table.index_column,
                            value_column=table.value_column,
                            unit_column=table.unit_column,
                        )
                
                # Remove empty tables from original tables dict
                for name in tables_to_remove:
                    if name in tables:
                        del tables[name]
                    if name in converted_tables:
                        del converted_tables[name]
                # Update id_columns to reflect conversion
                id_columns = ['stay_id']
    
    # Final validation - all tables should now have matching IDs
    # Note: Some tables may have been removed during conversion if they became empty
    for name, table in converted_tables.items():
        # Use helper function to support both WinTbl and ICUTable
        ids = _get_id_columns(table)
        if ids != id_columns:
            # 如果还有 ID 不匹配的表，说明转换失败
            if os.environ.get('DEBUG'):
                logger.warning(f"表 '{name}' ID 不匹配: {ids} vs {id_columns}")
            raise ValueError(
                f"Concept component '{name}' has identifier columns {ids}, "
                f"expected {id_columns}. Automatic ID conversion failed."
            )
    
    return id_columns or [], index_column, converted_tables

def _concat_component_frames(frames: list[pd.DataFrame], key_cols: list[str]) -> pd.DataFrame:
    """Outer-align components using a shared integer code map for their keys.

    Integer row codes retain first-seen union order and last-duplicate values.
    Reindexing by those codes preserves pandas' missing-value dtype promotion,
    without rebuilding/unioning tuple-valued MultiIndexes for every component.
    All metadata is local to this merge; no mutable input indices are cached.
    """
    keys = pd.concat([frame[key_cols] for frame in frames], ignore_index=True)
    codes = keys.groupby(key_cols, sort=False, dropna=False, observed=True).ngroup().to_numpy()
    retained = np.empty(len(keys), dtype=bool)
    offset = 0
    for frame in frames:
        end = offset + len(frame)
        retained[offset:end] = ~pd.Index(codes[offset:end]).duplicated(keep="last")
        offset = end
    # Deduplicate each input before deciding union order: the retained last
    # occurrence may appear later than other keys in that component.
    positions = np.flatnonzero(retained)
    first = ~pd.Index(codes[positions]).duplicated(keep="first")
    union_positions = positions[first]
    # One index roundtrip retains the old key dtype/NA normalization. It never
    # creates tuple objects for unions or hashes an index for alignment.
    spine = keys.iloc[union_positions].set_index(key_cols).index.to_frame(index=False)
    target = pd.Index(codes[union_positions])
    del keys, positions, first, union_positions
    aligned = [spine]
    offset = 0
    for frame in frames:
        end = offset + len(frame)
        row_codes = codes[offset:end]
        keep = retained[offset:end]
        offset = end
        values = frame.drop(columns=key_cols).iloc[np.flatnonzero(keep)]
        values.index = pd.Index(row_codes[keep])
        values = values.reindex(target)
        values.index = spine.index
        aligned.append(values)
    return pd.concat(aligned, axis=1, copy=False)


def _merge_tables(
    tables: Dict[str, ICUTable],
    *,
    how: str = "outer",
    ctx: Optional[ConceptCallbackContext] = None,  # Add ctx parameter
    sidecar_columns: Optional[Mapping[str, Iterable[str]]] = None,
    max_duration_at_start: Optional[Callable[[pd.Series], pd.Series]] = None,
) -> tuple[pd.DataFrame, list[str], Optional[str]]:
    """Merge component tables into a single DataFrame.

    ``sidecar_columns`` lets a concept owner carry a small, explicitly named
    set of columns through the same indexed concat as its public value.  This
    avoids rebuilding and joining a second wide frame for provenance columns
    such as the SOFA-2 observed/available receipts.
    """

    # Enable ID conversion for _merge_tables
    id_columns, index_column, converted_tables = _assert_shared_schema(
        tables, 
        ctx=ctx,  # Pass ctx for ID conversion
        convert_ids=True  # Enable automatic ID conversion
    )
    
    # Use converted tables if conversion happened
    if converted_tables:
        tables = converted_tables
    
    # Standardize index column names if they differ
    # (e.g., charttime from chartevents, starttime from inputevents)
    standardized_tables = {}
    for name, table in tables.items():
        # Avoid full data copy if possible
        frame = table.data
        
        # 展平MultiIndex列，避免合并时的MultiIndex错误
        if isinstance(frame.columns, pd.MultiIndex):
            # Must copy (shallow) if we are modifying columns
            frame = frame.copy(deep=False)
            new_cols = []
            for col in frame.columns:
                if isinstance(col, tuple):
                    # Join tuple elements, skipping empty strings
                    parts = [str(c) for c in col if c and str(c).strip()]
                    new_col = '_'.join(parts) if parts else name
                    new_cols.append(new_col)
                else:
                    new_cols.append(str(col))
            frame.columns = new_cols
        
        # Use helper function to support both WinTbl and ICUTable
        table_idx = _get_index_column(table)
        
        # Rename index column to the canonical name if it differs
        if table_idx and index_column and table_idx != index_column:
            if table_idx in frame.columns:
                frame = frame.rename(columns={table_idx: index_column})
        
        standardized_tables[name] = (frame, table)
    
    key_cols = id_columns + ([index_column] if index_column else [])
    merged: Optional[pd.DataFrame] = None
    
    # 首先检查所有表的时间类型，确定统一的目标类型
    target_time_type = None
    if index_column:
        for name, (frame, table) in standardized_tables.items():
            if index_column in frame.columns:
                if pd.api.types.is_numeric_dtype(frame[index_column]):
                    # 优先使用numeric（小时）类型
                    target_time_type = 'numeric'
                    break
        
        # 如果没有numeric类型，使用datetime
        if target_time_type is None:
            target_time_type = 'datetime'
    
    for name, (frame, table) in standardized_tables.items():
        # 跳过空表 - 它们对合并没有贡献，且可能有不正确的列类型
        if frame.empty:
            continue

        # 确保时间列类型与目标一致，避免后续被强制跳过
        frame = _ensure_time_column_type(
            frame,
            index_column=index_column,
            target_time_type=target_time_type,
            id_columns=id_columns,
            ctx=ctx,
            table_name=name,
        )
        
        # 处理 WinTbl (没有 value_column，使用 name 本身)
        from easyicu.table import WinTbl
        if isinstance(table, WinTbl):
            value_col = name  # WinTbl 的值列就是概念名本身
        else:
            value_col = table.value_column or name
            
        if value_col != name:
            frame = frame.rename(columns={value_col: name})
        
        # 如果重命名后 name 列仍不存在，尝试查找匹配的列（例如 gcs_min -> gcs）
        if name not in frame.columns:
            matching_cols = [c for c in frame.columns if c.startswith(name + '_') or c == name]
            if matching_cols:
                # Prefer min aggregation (for gcs, use gcs_min)
                if any('min' in c for c in matching_cols):
                    col_to_rename = [c for c in matching_cols if 'min' in c][0]
                else:
                    col_to_rename = matching_cols[0]
                frame = frame.rename(columns={col_to_rename: name})
        
        # 先处理frame中的重复列（例如合并多个item时可能产生重复的measuredat列）
        if frame.columns.duplicated().any():
            # 对于重复列，只保留第一个
            frame = frame.loc[:, ~frame.columns.duplicated()]
        
        # 只保留键列、值列和调用方显式声明的 owner sidecars，避免合并时
        # 的列冲突。Sidecars 与其值共享同一索引，只应在这一趟 concat 中
        # 物化一次。
        owner_sidecars = list((sidecar_columns or {}).get(name, ()))
        value_columns = list(dict.fromkeys([name, *owner_sidecars]))
        cols_to_keep = key_cols + value_columns
        # 确保所有列都存在
        cols_to_keep = [c for c in cols_to_keep if c in frame.columns]
        frame = frame[cols_to_keep]

        if max_duration_at_start and name in frame and key_cols:
            if set(key_cols).issubset(frame) and frame.duplicated(key_cols).any():
                # Same-start episodes cover the span of the longest one.
                frame = frame.assign(**{name: max_duration_at_start(frame[name])})
                groups = frame.groupby(
                    key_cols, sort=False, dropna=False, observed=True
                )
                frame = groups[name].max().reset_index()

        standardized_tables[name] = (frame, table)  # 🚀 update with processed frame

    # 🚀 FAST PATH: pd.concat(axis=1) for outer join with clean key columns
    # Replaces N-1 iterative pd.merge with single pd.concat — ~3-5x faster for SOFA (6 components)
    _use_concat_fast_path = (
        how == "outer"
        and len(standardized_tables) > 1
        and all(
            set(key_cols).issubset(frame.columns)
            for frame, _ in standardized_tables.values()
            if not frame.empty
        )
    )
    
    if _use_concat_fast_path:
        # 2026-05-19 fix: harmonise the dtype of id_columns across all
        # input frames before set_index, so a float64 NaN-bearing id from
        # one component does not collide with an int64 id from another and
        # poison the resulting MultiIndex (which then crashed downstream
        # SOFA / sep3 / news merges with "incompatible merge keys").
        _id_target_dtypes: dict = {}
        for kc in id_columns:
            kinds = []
            for frame, _ in standardized_tables.values():
                if frame.empty or kc not in frame.columns:
                    continue
                kinds.append(frame[kc].dtype)
            if not kinds or all(k == kinds[0] for k in kinds):
                continue
            # any float -> use nullable Int64 (keeps int semantics + NaN)
            if any(pd.api.types.is_float_dtype(k) for k in kinds) \
               and any(pd.api.types.is_integer_dtype(k) for k in kinds):
                _id_target_dtypes[kc] = 'Int64'
        component_frames = []
        for name, (frame, _) in standardized_tables.items():
            if frame.empty:
                continue
            if _id_target_dtypes:
                cast_map = {k: v for k, v in _id_target_dtypes.items() if k in frame.columns}
                if cast_map:
                    try:
                        frame = frame.astype(cast_map)
                    except Exception:
                        for k, v in cast_map.items():
                            try:
                                frame[k] = frame[k].astype(v)
                            except Exception:
                                logger.debug(
                                    "Failed to cast merge key %s to %s for concept %s",
                                    k,
                                    v,
                                    name,
                                    exc_info=True,
                                )
            # Keep the value and its explicitly authorised owner sidecars.
            selected = [
                column
                for column in [
                    name,
                    *(sidecar_columns or {}).get(name, ()),
                ]
                if column in frame.columns
            ]
            if selected:
                frame = frame[key_cols + selected]
            component_frames.append(frame)
        
        if component_frames:
            merged = _concat_component_frames(component_frames, key_cols)
        else:
            merged = None
    else:
        # FALLBACK: iterative merge (for inner join or edge cases)
        merged = None
        for name, (frame, table) in standardized_tables.items():
            if frame.empty:
                continue
            
            if merged is None:
                merged = frame
            else:
                try:
                    actual_key_cols = [col for col in key_cols if col in frame.columns and col in merged.columns]
                    if len(actual_key_cols) < len(key_cols):
                        missing_in_frame = [col for col in key_cols if col not in frame.columns]
                        missing_in_merged = [col for col in key_cols if col not in merged.columns]
                        raise ValueError(
                            f"concept_component_merge_failed: {name!r} lacks merge keys "
                            f"(component missing {missing_in_frame}, merged missing {missing_in_merged})"
                        )

                    duplicate_cols = [c for c in frame.columns if c in merged.columns and c not in actual_key_cols]
                    if duplicate_cols:
                        frame = frame.drop(columns=duplicate_cols)

                    # 2026-05-19 fix: harmonise join-key dtypes before the
                    # actual merge. Without this, MIMIC-III SOFA components
                    # crashed with
                    #   "incompatible merge keys [0] dtype('int64') and
                    #    dtype('float64'), must be the same type"
                    # because one SOFA component table came back with NaN-
                    # bearing icustay_id (pandas upcasts to float64) while
                    # the next was a clean int64. Same root cause hits
                    # `news`, `sep3`, `sofa_resp`, `vent_ind` etc.
                    for kc in actual_key_cols:
                        l_dt = merged[kc].dtype
                        r_dt = frame[kc].dtype
                        if l_dt == r_dt:
                            continue
                        if (pd.api.types.is_integer_dtype(l_dt) and pd.api.types.is_float_dtype(r_dt)) \
                           or (pd.api.types.is_float_dtype(l_dt) and pd.api.types.is_integer_dtype(r_dt)):
                            # promote both sides to nullable Int64 so NaN
                            # is preserved without forcing float semantics.
                            try:
                                merged[kc] = merged[kc].astype('Int64')
                                frame = frame.assign(**{kc: frame[kc].astype('Int64')})
                            except Exception:
                                merged[kc] = merged[kc].astype('float64')
                                frame = frame.assign(**{kc: frame[kc].astype('float64')})

                    merged = merged.merge(frame, on=actual_key_cols, how=how)
                except (ValueError, KeyError) as e:
                    if str(e).startswith("concept_component_merge_failed"):
                        raise
                    raise ValueError(
                        f"concept_component_merge_failed: {name!r} ({type(e).__name__}: {e})"
                    ) from e
                continue

    if merged is None:
        merged = pd.DataFrame(columns=key_cols)

    # Ensure each concept contributes a column even if its source table was empty
    expected_value_columns = list(standardized_tables.keys())
    for value_col in expected_value_columns:
        if value_col not in merged.columns:
            merged[value_col] = pd.Series(dtype="float64")

    return merged, id_columns, index_column

def _ensure_time_column_type(
    frame: pd.DataFrame,
    *,
    index_column: Optional[str],
    target_time_type: Optional[str],
    id_columns: Iterable[str] | None,
    ctx: Optional[ConceptCallbackContext],
    table_name: str,
) -> pd.DataFrame:
    """Coerce the time column to the desired type (hours or datetime).

    R ricu keeps component timelines aligned by ensuring every table uses
    the same relative hour axis. When some sub-concepts still expose
    datetime or timedelta columns, the previous implementation silently
    skipped them, causing downstream aggregates (like SOFA) to lose their
    component inputs. This helper mirrors ricu's behaviour by converting
    those columns to numeric hours whenever possible, leveraging the
    resolver's ``_align_time_to_admission`` fallback when context exists.
    """

    if not index_column or index_column not in frame.columns or not target_time_type:
        return frame

    series = frame[index_column]
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]

    if target_time_type == "numeric":
        if pd.api.types.is_numeric_dtype(series):
            return frame

        def _ensure_copy(data: pd.DataFrame) -> pd.DataFrame:
            return data if data is not frame else data.copy()

        working = frame

        if pd.api.types.is_timedelta64_dtype(series):
            working = _ensure_copy(working)
            working[index_column] = pd.to_timedelta(series, errors="coerce").dt.total_seconds() / 3600.0
            return working

        resolver = getattr(ctx, "resolver", None) if ctx else None
        data_source = getattr(ctx, "data_source", None) if ctx else None
        if resolver is not None and data_source is not None and hasattr(resolver, "_align_time_to_admission"):
            try:
                aligned = resolver._align_time_to_admission(  # type: ignore[attr-defined]
                    working.copy(),
                    data_source,
                    list(id_columns or []),
                    index_column,
                )
            except TYPED_VALUE_FAILURES:
                raise
            except Exception:
                aligned = None
            if isinstance(aligned, pd.DataFrame) and index_column in aligned.columns:
                aligned_series = aligned[index_column]
                if pd.api.types.is_numeric_dtype(aligned_series):
                    return aligned
                if pd.api.types.is_timedelta64_dtype(aligned_series):
                    aligned[index_column] = (
                        pd.to_timedelta(aligned_series, errors="coerce").dt.total_seconds() / 3600.0
                    )
                    return aligned
                working = aligned

        working = _ensure_copy(working)
        aligned_series = working[index_column]
        if pd.api.types.is_datetime64_any_dtype(aligned_series):
            # Filter id_columns to only those actually present in the DataFrame
            actual_id_cols = [col for col in (id_columns or []) if col in working.columns]
            if actual_id_cols:
                def _relative_hours(group: pd.Series) -> pd.Series:
                    valid = group.dropna()
                    if valid.empty:
                        return pd.Series(np.nan, index=group.index)
                    base = valid.iloc[0]
                    delta = group - base
                    return delta.dt.total_seconds() / 3600.0

                working[index_column] = working.groupby(actual_id_cols)[index_column].transform(
                    _relative_hours
                )
            else:
                valid = aligned_series.dropna()
                base = valid.iloc[0] if not valid.empty else pd.NaT
                working[index_column] = ((aligned_series - base).dt.total_seconds() / 3600.0)
            return working

        working[index_column] = pd.to_numeric(working[index_column], errors="coerce")
        return working

    if target_time_type == "datetime":
        if pd.api.types.is_datetime64_any_dtype(series):
            return frame
        working = frame if frame is not None else pd.DataFrame()
        working = working.copy()
        working[index_column] = pd.to_datetime(working[index_column], errors="coerce").dt.tz_localize(None)
        return working

    return frame

def _as_icutbl(
    frame: pd.DataFrame,
    *,
    id_columns: Iterable[str],
    index_column: Optional[str],
    value_column: str,
    unit_column: Optional[str] = None,
) -> ICUTable:
    """Create an :class:`ICUTable` from a plain DataFrame."""

    return ICUTable(
        data=frame,
        id_columns=list(id_columns),
        index_column=index_column,
        value_column=value_column,
        unit_column=unit_column,
    )

def _ensure_time_index(table: ICUTable) -> ICUTable:
    """Ensure that a time-indexed table is sorted and gap-free."""

    data = table.data.copy()
    idx = table.index_column
    if idx and not data.empty:
        data = data.sort_values(table.id_columns + [idx])
    return ICUTable(
        data=data,
        id_columns=list(table.id_columns),
        index_column=table.index_column,
        value_column=table.value_column,
        unit_column=table.unit_column,
        time_columns=list(table.time_columns),
    )

def _infer_interval_from_table(table: ICUTable) -> Optional[pd.Timedelta]:
    idx = table.index_column
    if not idx:
        return None

    data = table.data.copy()
    # 只有在不是numeric类型时才转换为datetime
    if not pd.api.types.is_numeric_dtype(data[idx]):
        data[idx] = pd.to_datetime(data[idx], errors="coerce")
    data = data.dropna(subset=[idx])
    if data.empty:
        return None

    if table.id_columns:
        diffs = []
        for _, group in data.sort_values(table.id_columns + [idx]).groupby(table.id_columns):
            series = group[idx].diff()
            diffs.append(series)
        diffs = pd.concat(diffs, axis=0)
    else:
        diffs = data.sort_values(idx)[idx].diff()

    diffs = diffs[diffs > pd.Timedelta(0)]
    if diffs.empty:
        return None

    return diffs.min()

def _merge_intervals(
    df: pd.DataFrame,
    *,
    id_columns: Iterable[str],
    start_col: str,
    end_col: str,
    max_gap: pd.Timedelta,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=list(id_columns) + ["__start", "__end"])

    # Sort by ID and start time
    sort_cols = list(id_columns) + [start_col]
    df = df.sort_values(sort_cols).copy()

    # Vectorized interval merging
    # 1. Calculate running maximum of end time per group
    #    (groupby().cummax() is efficient)
    df['cum_max_end'] = df.groupby(list(id_columns))[end_col].cummax()
    
    # 2. Get previous row's cumulative max end
    #    (shift globally, but we'll handle group boundaries via mask)
    prev_max_end = df['cum_max_end'].shift()
    
    # 3. Identify start of new interval groups
    #    Condition: Current start > Previous Max End + Gap
    #    OR: It's the first row of a patient (ID change)
    
    # Check gap condition
    gap_condition = df[start_col] > (prev_max_end + max_gap)
    
    # Check ID change (first row of each ID group)
    # Since we sorted by ID, ~duplicated(keep='first') identifies the first row of each group
    is_first_row = ~df.duplicated(subset=id_columns, keep='first')
    
    # Combine conditions
    is_new_group = gap_condition | is_first_row
    
    # 4. Assign group IDs
    df['group_id'] = is_new_group.cumsum()
    
    # 5. Aggregate to find min start and max end for each group
    agg_dict = {start_col: 'min', end_col: 'max'}
    
    # Group by ID columns + group_id
    # We include id_columns in groupby to preserve them in the result
    merged = df.groupby(list(id_columns) + ['group_id'], as_index=False).agg(agg_dict)
    
    # Drop the temporary group_id
    merged = merged.drop(columns=['group_id'])
    
    # Rename columns to match expected output if needed (but here they are already correct)
    # The caller expects __start and __end columns, which are preserved if start_col/end_col are __start/__end
    
    return merged

# ============================================================================
# AUMC-specific callbacks
# ============================================================================

def _callback_aumc_death(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """AUMC death callback (SUPERSEDED — not on the active extraction path).

    NOTE (2026-07-16): the live `death` extraction dispatches through
    ``callback_apply._apply_callback`` (``if expr == "aumc_death"``), which applies the
    ricu 72h-of-ICU-discharge proxy in the loader's minute scale. This
    CALLBACK_REGISTRY entry has no consumer for `death`; it is kept only for backward
    compatibility and must not be reused without correcting its millisecond threshold.

    R ricu logic: x[, val_var := is_true(index_var - val_var < hours(72L))]
    where index_var = dateofdeath, val_var = dischargedat
    
    - If dateofdeath is NA: death = FALSE (survived)
    - If dateofdeath is not NA and (dateofdeath - dischargedat) < 72h: death = TRUE
    - Time is in milliseconds in AUMC, 72 hours = 72 * 3600 * 1000 ms
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    # Get the single input table
    input_table = list(tables.values())[0]
    data = input_table.df.copy()
    
    if data.empty:
        return _empty_icutbl(ctx)
    
    id_columns = input_table.id_columns
    # For AUMC death: index_var = dateofdeath, val_var = dischargedat
    index_column = input_table.index_column or ctx.index_column  # dateofdeath
    value_column = input_table.value_column  # dischargedat
    
    # R ricu logic: is_true(dateofdeath - dischargedat < 72 hours)
    # is_true returns TRUE only if the condition is TRUE (not NA)
    # If dateofdeath is NA, result is FALSE (survived)
    
    # AUMC times are in milliseconds, 72 hours = 72 * 3600 * 1000 = 259200000 ms
    hours_72_ms = 72 * 3600 * 1000
    
    if index_column in data.columns and value_column in data.columns:
        # dateofdeath and dischargedat
        dateofdeath = pd.to_numeric(data[index_column], errors='coerce')
        dischargedat = pd.to_numeric(data[value_column], errors='coerce')
        
        # is_true: returns TRUE only if condition is TRUE (not NA)
        # If dateofdeath is NA, the subtraction result is NA, so is_true returns FALSE
        diff = dateofdeath - dischargedat
        # death = TRUE if dateofdeath is not NA AND (dateofdeath - dischargedat) < 72h
        data['death'] = (~dateofdeath.isna() & (diff < hours_72_ms)).astype(bool)
    else:
        # If columns are missing, mark all as death=False (conservative - assume survived)
        data['death'] = False
    
    output_cols = list(id_columns) + ['death']
    result = data[output_cols].copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=None, value_column='death')

def _callback_sic_death(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """SICdb death callback (SUPERSEDED — not on the active extraction path).

    NOTE (2026-07-16): the live `death` extraction dispatches through
    ``callback_apply._apply_callback`` (``if expr == "sic_death"``), which now reads
    a HospitalDischargeType labelled Deceased/Sterbefall for in-hospital mortality. Flagging any
    non-null OffsetOfDeath (below) captures registry deaths up to ~1yr of follow-up
    (~annual mortality, not in-hospital) and must not be reused.

    SICdb stores OffsetOfDeath in seconds from ICU admission.
    If OffsetOfDeath is NaN, patient survived.
    If OffsetOfDeath is not NaN, patient died.

    Returns DataFrame with CaseID, charttime (OffsetOfDeath in hours), death (bool).
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)

    input_table = list(tables.values())[0]
    data = input_table.df.copy()

    if data.empty:
        return _empty_icutbl(ctx)

    id_columns = input_table.id_columns

    # OffsetOfDeath is the index_var in concept-dict.json
    offset_col = input_table.index_column or 'OffsetOfDeath'

    if offset_col not in data.columns:
        # Fall back: look for any column with "death" in name
        for c in data.columns:
            if 'death' in c.lower():
                offset_col = c
                break

    if offset_col in data.columns:
        offset_vals = pd.to_numeric(data[offset_col], errors='coerce')
        # death = TRUE if OffsetOfDeath is not NaN
        data['death'] = (~offset_vals.isna()).astype(bool)
        # Convert offset from seconds to hours for charttime
        data['charttime'] = offset_vals / 3600.0
    else:
        data['death'] = False
        data['charttime'] = np.nan

    output_cols = list(id_columns) + ['charttime', 'death']
    output_cols = [c for c in output_cols if c in data.columns]
    result = data[output_cols].copy()

    return _as_icutbl(result, id_columns=id_columns, index_column='charttime', value_column='death')


def _callback_aumc_bxs(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """AUMC blood gas callback: negates values where direction is '-'.
    
    Similar to ricu's: x[get(dir_var) == "-", val_var := -1L * get(val_var)]
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    # Typically receives two tables: value and direction
    # Find the value table and direction table
    value_table = None
    dir_table = None
    
    for name, tbl in tables.items():
        if 'dir' in name.lower() or 'direction' in name.lower():
            dir_table = tbl
        else:
            value_table = tbl
    
    if value_table is None:
        # If no direction table, just return the first table
        return list(tables.values())[0]
    
    data = value_table.df.copy()
    if data.empty:
        return value_table
    
    id_columns = value_table.id_columns
    index_column = value_table.index_column or ctx.index_column
    value_column = value_table.value_column or ctx.concept_name
    
    # If we have direction information, merge it
    if dir_table is not None:
        dir_data = dir_table.df
        merge_cols = list(id_columns)
        if index_column and index_column in data.columns and index_column in dir_data.columns:
            merge_cols.append(index_column)
        
        if merge_cols:
            data = data.merge(dir_data, on=merge_cols, how='left', suffixes=('', '_dir'))
            dir_column = dir_table.value_column or 'direction'
            
            # Negate values where direction is '-'
            if dir_column in data.columns:
                mask = data[dir_column] == '-'
                if value_column in data.columns:
                    data.loc[mask, value_column] = -1 * data.loc[mask, value_column]
    
    output_cols = list(id_columns) + ([index_column] if index_column else []) + [value_column]
    output_cols = [c for c in output_cols if c in data.columns]
    result = data[output_cols].copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column=value_column)

def _callback_aumc_rass(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """AUMC RASS callback: extracts first 2 characters as integer.
    
    Similar to ricu's: as.integer(substr(x, 1L, 2L))
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    input_table = list(tables.values())[0]
    data = input_table.df.copy()
    
    if data.empty:
        return input_table
    
    id_columns = input_table.id_columns
    index_column = input_table.index_column or ctx.index_column
    value_column = input_table.value_column or ctx.concept_name
    
    if value_column in data.columns:
        # Extract first 2 characters and convert to integer
        data[value_column] = data[value_column].astype(str).str[:2]
        data[value_column] = pd.to_numeric(data[value_column], errors='coerce')
    
    output_cols = list(id_columns) + ([index_column] if index_column else []) + [value_column]
    output_cols = [c for c in output_cols if c in data.columns]
    result = data[output_cols].dropna(subset=[value_column]).copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column=value_column)

def _callback_aumc_dur(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """AUMC duration callback: calc duration from start to stop by group.
    
    Replicates ricu's aumc_dur which calls calc_dur(x, val_var, index_var(x), stop_var, grp_var).
    
    IMPORTANT: AUMC times are already in MINUTES (converted by datasource.py load_table).
    R ricu flow:
    1. ms_as_mins: as.integer(x / 6e4) - floors to integer minutes (done in datasource.py)
    2. re_time: round_to(x, 60) - floors to hours (60 min intervals)
    3. calc_dur: max(stop_hours) - min(start_hours)
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    input_table = list(tables.values())[0]
    data = input_table.df.copy()
    
    if data.empty:
        return input_table
    
    id_columns = input_table.id_columns
    index_column = input_table.index_column or ctx.index_column
    value_column = ctx.concept_name  # e.g., dopa_dur
    
    # Get metadata from item definition
    item_def = getattr(ctx, 'item_definition', None) if hasattr(ctx, 'item_definition') else None
    stop_var = None
    grp_var = None
    
    if item_def:
        stop_var = item_def.get('stop_var')
        grp_var = item_def.get('grp_var')
    
    if not stop_var or stop_var not in data.columns:
        # Fall back to common AUMC stop column names
        for candidate in ['stop', 'endtime', 'stoptime']:
            if candidate in data.columns:
                stop_var = candidate
                break
    
    if not stop_var or stop_var not in data.columns:
        # Can't calculate duration without stop time
        logger.warning(f"aumc_dur: stop_var not found for {ctx.concept_name}, columns: {data.columns.tolist()}")
        return input_table
    
    if not index_column or index_column not in data.columns:
        logger.warning(f"aumc_dur: index_column '{index_column}' not found, columns: {data.columns.tolist()}")
        return input_table
    
    # Build grouping columns
    # NOTE: We use grp_var (orderid) to calculate per-order duration initially,
    # but the final merge_ranges is done in vaso60 callback, not here.
    group_cols = list(id_columns)
    if grp_var and grp_var in data.columns:
        group_cols.append(grp_var)
    
    # Ensure numeric types for time columns
    data[index_column] = pd.to_numeric(data[index_column], errors='coerce')
    data[stop_var] = pd.to_numeric(data[stop_var], errors='coerce')
    
    # Drop rows with NaN times
    data = data.dropna(subset=[index_column, stop_var])
    
    if data.empty:
        result = pd.DataFrame(columns=group_cols + [index_column, value_column])
        return _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column=value_column)
    
    # AUMC times are already in MINUTES (converted by datasource.py from ms)
    # Just use them directly as integers
    data['_start_mins'] = data[index_column].astype(int)
    data['_stop_mins'] = data[stop_var].astype(int)
    
    # Group and aggregate: min(start), max(stop) in minutes
    if group_cols:
        agg_dict = {
            '_start_mins': 'min',  # min start time (integer minutes)
            '_stop_mins': 'max'    # max stop time (integer minutes)
        }
        
        grouped = data.groupby(group_cols, dropna=False).agg(agg_dict).reset_index()
    else:
        # No grouping - aggregate over entire dataset per row
        grouped = data.copy()
    
    # R ricu re_time floors to hours: round_to(mins, 60) = floor(mins/60)*60
    # Then calc_dur: duration = max_stop_hours - min_start_hours
    # Combined: duration = floor(max_stop_mins/60) - floor(min_start_mins/60)
    start_hours_floor = (grouped['_start_mins'] / 60.0).apply(lambda x: int(x) if pd.notna(x) else x)
    stop_hours_floor = (grouped['_stop_mins'] / 60.0).apply(lambda x: int(x) if pd.notna(x) else x)
    duration_hours = stop_hours_floor - start_hours_floor
    
    grouped[value_column] = duration_hours.astype(float)
    
    # Index column is start time in hours (floored)
    grouped[index_column] = start_hours_floor.astype(float)
    
    # Keep group cols, index_column, and value column
    keep_cols = group_cols + [index_column, value_column]
    result = grouped[[col for col in keep_cols if col in grouped.columns]].copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column=value_column)

def _callback_blood_cell_ratio(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate blood cell ratios (e.g., lymphocytes, neutrophils as percentage).
    
    R ricu logic:
      blood_cell_ratio <- function(x, val_var, unit_var, env, ...) {
        x <- add_concept(x, env, "wbc")
        x <- x[, c(val_var, "wbc", unit_var) := list(
          100 * get(val_var) / get("wbc"), NULL, "%"
        )]
        x
      }
    
    This callback:
    1. Loads WBC (white blood cell count) concept
    2. Calculates percentage: 100 * cell_count / wbc
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    input_table = list(tables.values())[0]
    data = input_table.data.copy()
    
    if data.empty:
        return input_table
    
    id_columns = input_table.id_columns
    index_column = input_table.index_column or ctx.index_column
    value_column = input_table.value_column or ctx.concept_name
    
    # Ensure numeric
    if value_column in data.columns:
        data[value_column] = pd.to_numeric(data[value_column], errors='coerce')
    assessment_column = f"{ctx.concept_name}_assessment_reason"
    data[assessment_column] = "missing_wbc_measurement"
    
    # Try to load WBC concept for ratio calculation
    try:
        # Get patient IDs from current data
        patient_ids = None
        if id_columns and id_columns[0] in data.columns:
            patient_ids = data[id_columns[0]].unique().tolist()
        
        # Load WBC concept
        from easyicu.api import load_concepts
        wbc_df = load_concepts(
            ['wbc'],
            database=ctx.database if hasattr(ctx, 'database') else None,
            patient_ids={id_columns[0]: patient_ids} if patient_ids and id_columns else None,
            verbose=False
        )
        
        if wbc_df is not None and not wbc_df.empty and 'wbc' in wbc_df.columns:
            # Find matching time columns in both dataframes
            # WBC from load_concepts uses 'charttime', but source data may use 'measuredat'
            time_col_candidates = ['charttime', 'measuredat', 'measuredat_minutes', 'datetime', 'observationoffset']
            
            data_time_col = None
            wbc_time_col = None
            for col in time_col_candidates:
                if col in data.columns and data_time_col is None:
                    data_time_col = col
                if col in wbc_df.columns and wbc_time_col is None:
                    wbc_time_col = col
            
            # Also check the declared index_column
            if index_column and index_column in data.columns:
                data_time_col = index_column
            
            if data_time_col and wbc_time_col:
                from ..utils.callback_utils import blood_cell_ratio_at_hour
                data = blood_cell_ratio_at_hour(
                    data, wbc_df, id_columns=list(id_columns), value_column=value_column,
                    time_column=data_time_col, wbc_time_column=wbc_time_col,
                    reason_column=assessment_column, unit_column=input_table.unit_column,
                )
                data[assessment_column] = data[assessment_column].replace({"calculated_from_wbc": "ratio_computed"})
            else:
                # A patient-level "latest WBC" is not a valid time-aligned
                # denominator. Preserve the row for audit, but fail closed.
                data[value_column] = np.nan
                data[assessment_column] = "missing_wbc_time_alignment"
                    
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as e:
        raise RuntimeError(
            f"wbc_ratio_calculation_failed: {value_column} ({type(e).__name__}: {e})"
        ) from e

    # Never return an absolute numerator under a percentage concept. Retaining
    # the structured reason keeps the unavailable value attributable.
    data.loc[data[assessment_column] != "ratio_computed", value_column] = np.nan
    output_cols = list(id_columns) + ([index_column] if index_column else []) + [
        value_column,
        assessment_column,
    ]
    output_cols = [c for c in output_cols if c in data.columns]
    result = data[output_cols].copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column=value_column)

def miiv_age(frame: pd.DataFrame, *, data_source: ICUDataSourceProtocol,
             value_column: str) -> pd.DataFrame:
    """Age at each ICU admission in whole years, preserving anchor_age=91.

    The privacy top code describes age in the anchor year, not an exact age
    that can be advanced with calendar time. Uncapped ages use icustays.intime;
    hospitalization time is deliberately not a fallback for missing evidence.
    """
    if frame.empty:
        return frame.copy()
    if data_source is None:
        raise ValueError("miiv_age requires patients.anchor_year and icustays.intime")

    from ..datasource import FilterOp, FilterSpec

    key = "stay_id" if "stay_id" in frame else "subject_id"
    stays = data_source.load_table(
        "icustays", columns=["subject_id", "stay_id", "intime"],
        filters=[FilterSpec(column=key, op=FilterOp.IN, value=frame[key].dropna().unique().tolist())],
        verbose=False,
    )
    stays = stays.data if hasattr(stays, "data") else stays
    join_keys = [name for name in ("subject_id", "stay_id") if name in frame]
    result = frame.merge(
        stays.rename(columns={"intime": "_miiv_intime"}), on=join_keys, how="left",
        validate="many_to_one" if "stay_id" in join_keys else "one_to_many",
    )
    patients = data_source.load_table(
        "patients", columns=["subject_id", "anchor_year"],
        filters=[FilterSpec(column="subject_id", op=FilterOp.IN,
                            value=result.subject_id.dropna().unique().tolist())], verbose=False,
    )
    patients = patients.data if hasattr(patients, "data") else patients
    result = result.merge(patients.rename(columns={"anchor_year": "_miiv_anchor_year"}),
                          on="subject_id", how="left", validate="many_to_one")
    anchor_age = pd.to_numeric(result[value_column], errors="coerce")
    anchor_year = pd.to_numeric(result["_miiv_anchor_year"], errors="coerce")
    admission_year = pd.to_datetime(result["_miiv_intime"], errors="coerce").dt.year
    result[value_column] = (anchor_age + admission_year - anchor_year).mask(anchor_age.eq(91).fillna(False), 91)
    return result.drop(columns=["_miiv_intime", "_miiv_anchor_year"])


# ============================================================================
# MIMIC-III-specific callbacks
# ============================================================================

def _callback_mimic_age(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """MIMIC-III age callback: convert dob to age in years at ICU admission.
    
    R ricu logic for mimic_age (transform_fun wrapper):
      mimic_age <- function(x) {
        x <- as.double(x, units = "days") / -365
        ifelse(x > 90, 90, x)
      }
    
    In MIMIC-III, age is calculated from date of birth (dob) to ICU admission (intime).
    R ricu's change_id mechanism converts dob to (intime - dob) time difference.
    Then mimic_age converts days to years and caps at 90.
    
    MIMIC-III patients >= 89 years old at admission have shifted dob to obfuscate age.
    These patients get age = 90 (capped).
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    input_table = list(tables.values())[0]
    data = input_table.df.copy()
    
    if data.empty:
        return _empty_icutbl(ctx)
    
    id_columns = input_table.id_columns
    
    # Determine database and stay-level ID column
    db_name = getattr(ctx, 'db_name', 'mimic')
    stay_id_col = 'icustay_id' if db_name == 'mimic' else 'stay_id'
    
    # Check if 'age' column already exists (some MIMIC-III setups have it)
    if 'age' in data.columns:
        data['age'] = pd.to_numeric(data['age'], errors='coerce')
        # Cap at 90 (R ricu: ifelse(x > 90, 90, x))
        data.loc[data['age'] > 90, 'age'] = 90
    elif 'anchor_age' in data.columns:
        # MIMIC-IV style anchor_age
        data['age'] = pd.to_numeric(data['anchor_age'], errors='coerce')
        data.loc[data['age'] > 90, 'age'] = 90
    elif 'dob' in data.columns:
        # MIMIC-III: Calculate age from dob and intime
        # Need to load icustays to get intime for each patient
        data_source = getattr(ctx, 'data_source', None)
        
        if data_source is None:
            # Cannot calculate age without data source
            return _empty_icutbl(ctx)
        
        try:
            # Load icustays to get intime
            icustays = data_source.load_table(
                'icustays', 
                columns=['subject_id', stay_id_col, 'intime'],
                verbose=False
            )
            if hasattr(icustays, 'data'):
                icustays = icustays.data
            
            # Merge patients with icustays to get intime
            data = data.merge(icustays, on='subject_id', how='inner')
            
            # 2026-05-19 fix: MIMIC-III shifts dob to year 2300+ for patients
            # >=89 to obfuscate age. pandas.to_datetime crashes outright on
            # year 2300 because datetime64[ns] tops out at year 2262
            # ("OverflowError: Overflow in int64 addition"). Parse Y/M/D
            # straight out of the string instead and do year-arithmetic age,
            # which mirrors R ricu's intent and never overflows. Cap is
            # applied below by the > 90 mask.
            def _ymd(series: pd.Series):
                # Expect ISO-like 'YYYY-MM-DD ...' which is how MIMIC-III
                # ships these columns. Anything else returns NaN.
                s = series.astype(str).str.extract(
                    r'^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})'
                )
                return (
                    pd.to_numeric(s['year'], errors='coerce'),
                    pd.to_numeric(s['month'], errors='coerce'),
                    pd.to_numeric(s['day'], errors='coerce'),
                )

            d_y, d_m, d_d = _ymd(data['dob'])
            i_y, i_m, i_d = _ymd(data['intime'])
            year_diff = i_y - d_y
            before_birthday = (i_m < d_m) | ((i_m == d_m) & (i_d < d_d))
            before_birthday = before_birthday.fillna(False).astype(int)
            age_years = (year_diff - before_birthday).astype(float)
            
            # Cap at 90 (R ricu: ifelse(x > 90, 90, x))
            age_years = np.where(age_years > 90, 90, age_years)
            data['age'] = age_years
            
            # Update id_columns to include stay-level ID
            if stay_id_col in data.columns:
                id_columns = [stay_id_col]
            
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            # Age is anchored to ICU admission. An admittime-based age would
            # be another estimand and an empty table would read as "no age";
            # fail with the cause instead.
            raise RuntimeError(
                f"mimic_age_intime_load_failed: ({type(exc).__name__}: {exc})"
            ) from exc
    else:
        # Cannot calculate age
        return _empty_icutbl(ctx)
    
    # Remove missing ages
    data = data.dropna(subset=['age'])
    
    output_cols = list(id_columns) + ['age']
    result = data[[c for c in output_cols if c in data.columns]].copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=None, value_column='age')

def _callback_mimic_abx_presc(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """MIMIC-III antibiotic prescription callback.
    
    R ricu logic:
      mimic_abx_presc <- function(x, val_var, ...) {
        idx <- index_var(x)
        x <- x[, c(idx, val_var) := list(get(idx) + mins(720L), TRUE)]
        x
      }
    
    This callback:
    1. Shifts the time index forward by 720 minutes (12 hours)
    2. Sets the value to TRUE (antibiotic was prescribed)
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    input_table = list(tables.values())[0]
    data = input_table.df.copy()
    
    if data.empty:
        return _empty_icutbl(ctx)
    
    id_columns = input_table.id_columns
    index_column = input_table.index_column or ctx.index_column
    
    # Move the date-only order to noon (720 minutes) in the index's own type.
    if index_column and index_column in data.columns:
        from .mimic_prescription_time import shift_index_minutes

        data[index_column] = shift_index_minutes(data[index_column])
    
    # Set value to TRUE
    data['abx'] = True
    
    output_cols = list(id_columns) + ([index_column] if index_column and index_column in data.columns else []) + ['abx']
    result = data[[c for c in output_cols if c in data.columns]].copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column='abx')

def _callback_mimic_kg_rate(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """MIMIC-III weight-normalized rate callback.
    
    R ricu logic:
      mimic_kg_rate <- function(x, val_var, unit_var, env, ...) {
        x <- add_weight(x, env, "weight")
        x <- x[, c(val_var, unit_var) := list(
          get(val_var) / get("weight"), sub("mcgmin", "mcg/kg/min", get(unit_var))
        )]
        x
      }
    
    This callback:
    1. Adds patient weight to the data
    2. Divides the rate value by weight
    3. Updates the unit from mcgmin to mcg/kg/min
    """
    if not tables or len(tables) == 0:
        return _empty_icutbl(ctx)
    
    input_table = list(tables.values())[0]
    source_data = getattr(input_table, "data", getattr(input_table, "df", None))
    if source_data is None:
        return _empty_icutbl(ctx)
    data = source_data.copy()
    
    if data.empty:
        return _empty_icutbl(ctx)
    
    id_columns = input_table.id_columns
    index_column = input_table.index_column or ctx.index_column
    value_column = input_table.value_column or ctx.concept_name
    unit_column = input_table.unit_column
    
    # Determine the primary ID column for MIMIC-III
    id_col = 'icustay_id' if 'icustay_id' in id_columns else (id_columns[0] if id_columns else 'stay_id')
    
    if value_column not in data.columns:
        return _empty_icutbl(ctx)

    data[value_column] = pd.to_numeric(data[value_column], errors='coerce')
    normalized = False

    # Try to load weight data and join. Missing/invalid weight must propagate
    # to NA rather than leaking raw mcg/min values into a mcg/kg/min concept.
    try:
        weight_df = _load_concept_for_callback(ctx, 'weight')
        if weight_df is not None and not weight_df.empty and "weight" in weight_df.columns:
            # Get weight ID column
            weight_id_col = 'icustay_id' if 'icustay_id' in weight_df.columns else (
                'stay_id' if 'stay_id' in weight_df.columns else id_col
            )

            if weight_id_col in weight_df.columns and id_col in data.columns:
                weight_work = weight_df[[weight_id_col, "weight"]].rename(
                    columns={"weight": "__weight_kg"}
                )
                weight_work["__weight_kg"] = pd.to_numeric(
                    weight_work["__weight_kg"],
                    errors='coerce',
                )
                weight_work.loc[weight_work["__weight_kg"] <= 0, "__weight_kg"] = np.nan

                # Get first usable weight per patient.
                weight_agg = (
                    weight_work.dropna(subset=["__weight_kg"])
                    .groupby(weight_id_col, as_index=False)["__weight_kg"]
                    .first()
                )

                # Merge weight into data
                data = data.merge(weight_agg, left_on=id_col, right_on=weight_id_col, how='left')

                if "__weight_kg" in data.columns:
                    data["__weight_kg"] = pd.to_numeric(data["__weight_kg"], errors='coerce')
                    data[value_column] = data[value_column] / data["__weight_kg"]
                    normalized = True
                    data = data.drop(columns=["__weight_kg"], errors='ignore')
    except TYPED_VALUE_FAILURES:
        raise  # a typed failure keeps its type (D10D)
    except Exception as exc:
        raise RuntimeError(
            f"mimic_kg_rate_weight_load_failed: weight for {value_column} "
            f"could not be loaded ({type(exc).__name__}: {exc})"
        ) from exc

    if not normalized:
        data[value_column] = np.nan

    # Update unit if present
    if unit_column and unit_column in data.columns:
        data[unit_column] = data[unit_column].astype(str).str.replace('mcgmin', 'mcg/kg/min', regex=False)
    
    # Build output columns
    output_cols = list(id_columns) + ([index_column] if index_column and index_column in data.columns else []) + [value_column]
    if unit_column and unit_column in data.columns:
        output_cols.append(unit_column)
    output_cols = [c for c in output_cols if c in data.columns]
    result = data[output_cols].dropna(subset=[value_column]).copy()
    
    return _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column=value_column)


def _callback_bmi(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    merged, id_columns, _ = _merge_tables(tables, ctx=ctx, how="inner")
    if merged.empty:
        # ``_merge_tables`` guarantees the component columns (weight/height),
        # not the derived output column.  ICUTable validates its value column
        # even for an empty frame, so materialise the public BMI schema before
        # returning structural non-availability.
        empty = merged[id_columns].copy()
        empty["bmi"] = pd.Series(dtype="float64")
        return _as_icutbl(
            empty,
            id_columns=id_columns,
            index_column=None,
            value_column="bmi",
        )

    weight = merged["weight"]
    height = merged["height"]
    height_m = np.where(height > 10, height / 100.0, height)
    bmi = weight / np.where(height_m == 0, np.nan, height_m**2)
    merged = merged.assign(bmi=bmi)
    merged = merged[id_columns + ["bmi"]]
    merged = merged.replace([np.inf, -np.inf], np.nan).dropna(subset=["bmi"])
    merged = merged[(merged["bmi"] >= 10) & (merged["bmi"] <= 100)]

    return _as_icutbl(merged.reset_index(drop=True), id_columns=id_columns, index_column=None, value_column="bmi")


def _callback_anion_gap(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Derived concept: serum anion gap = Na - (Cl + HCO3).

    Inputs are ``na``, ``cl`` and ``bicar`` (all in mEq/L). The three
    components are joined on (id, time) and the difference is computed
    row-wise. Rows missing any component are dropped. Values outside a
    permissive physiological window are filtered to suppress lab noise.

    Normal range: 8-16 mEq/L. Elevated AG (>16) indicates metabolic
    acidosis with unmeasured anions (lactate, ketones, uremia, toxins);
    low AG (<4) typically reflects hypoalbuminemia or lab error.
    """
    merged, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="inner")
    if merged.empty:
        keep = id_columns + ([index_column] if index_column else [])
        empty = merged[keep].copy() if all(c in merged.columns for c in keep) else pd.DataFrame(columns=keep)
        empty["anion_gap"] = pd.Series(dtype="float64")
        return _as_icutbl(
            empty,
            id_columns=id_columns,
            index_column=index_column,
            value_column="anion_gap",
        )

    na = pd.to_numeric(merged["na"], errors="coerce")
    cl = pd.to_numeric(merged["cl"], errors="coerce")
    bicar = pd.to_numeric(merged["bicar"], errors="coerce")
    anion_gap = na - (cl + bicar)

    keep = id_columns + ([index_column] if index_column else [])
    out = merged[keep].copy()
    out["anion_gap"] = anion_gap
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["anion_gap"])
    # Permissive physiological filter; standard reference is 8-16 mEq/L
    # but we keep abnormal values up to 40 (severe metabolic acidosis)
    # and down to -10 (lab error / extreme hypoalbuminemia).
    out = out[(out["anion_gap"] >= -10) & (out["anion_gap"] <= 50)]

    return _as_icutbl(
        out.reset_index(drop=True),
        id_columns=id_columns,
        index_column=index_column,
        value_column="anion_gap",
    )


def _callback_bounds_qc(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Flag source observations before aggregation without endorsing tails.

    The public concept keeps its reviewed bounds. Its audit-only raw sibling
    bypasses those bounds, retaining candidate extremes for specimen, repeat
    and paired-panel review. Status 1 means outside the public range, never
    "clinically confirmed"; 2 denotes a non-finite or non-numeric value.
    """
    name = ctx.concept_name.removesuffix("_qc")
    raw_name = f"{name}_raw"
    table = tables[raw_name]
    definition = ctx.resolver.dictionary[name]
    keys = list(table.id_columns) + ([table.index_column] if table.index_column else [])
    out = table.data[keys + [raw_name]].copy()
    numeric = pd.to_numeric(out[raw_name], errors="coerce")
    finite = numeric.notna() & np.isfinite(numeric)
    outside = pd.Series(False, index=out.index)
    if definition.minimum is not None:
        outside |= numeric.lt(definition.minimum)
    if definition.maximum is not None:
        outside |= numeric.gt(definition.maximum)
    quality = pd.Series(np.nan, index=out.index, dtype="float64")
    quality.loc[finite] = outside.loc[finite].astype(float)
    quality.loc[out[raw_name].notna() & ~finite] = 2.0
    out[ctx.concept_name] = quality
    return _as_icutbl(
        out[keys + [ctx.concept_name]],
        id_columns=list(table.id_columns), index_column=table.index_column,
        value_column=ctx.concept_name,
    )


def _cvp_dbp_tables(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> tuple[Dict[str, ICUTable], bool]:
    """Load only declared invasive DBP channels without changing public DBP.

    The private ``dbp_invasive`` component is never a dictionary concept or
    output column. Direct callers can supply that explicitly sourced table;
    an unlabelled DBP table alone cannot establish arterial evidence.
    """
    from dataclasses import replace

    from . import ConceptDictionary, ConceptResolver
    from .source_channel import source_channel

    dictionary = getattr(ctx.resolver, "dictionary", None)
    definition = dictionary.get("dbp") if dictionary is not None else None
    if definition is None:
        return tables, False
    sources = definition.for_data_source(ctx.data_source.config)
    invasive = [s for s in sources if (source_channel(s) or "").startswith("invasive")]
    has_cuff = any(source_channel(s) == "nibp" for s in sources)
    if "dbp_invasive" in tables or not invasive:
        return tables, has_cuff
    result = dict(tables)
    if len(invasive) == len(sources):
        if "dbp" in tables:
            result["dbp_invasive"] = tables["dbp"]
        return result, has_cuff
    subset = replace(definition, sources={ctx.data_source.config.name: invasive})
    resolver = ConceptResolver(ConceptDictionary({"dbp": subset}))
    options = dict(ctx.kwargs or {})
    dbp = tables.get("dbp")
    if dbp is not None and dbp.index_column:
        options["align_to_admission"] = pd.api.types.is_numeric_dtype(dbp.data[dbp.index_column])
    result["dbp_invasive"] = resolver._load_single_concept(
        "dbp", ctx.data_source, aggregator="auto", patient_ids=ctx.patient_ids,
        interval=ctx.interval, verbose=False, **options,
    )
    return result, has_cuff


def _callback_cvp_artefact_filter(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Keep R2-bounded CVP; expose high values and suspected artefacts as QC."""
    if str(getattr(getattr(ctx.data_source, "config", None), "name", "")) in {"sic", "sic_demo"}:
        from .sicdb_sources import filter_cvp

        return filter_cvp(tables, ctx)
    # Non-SIC CVP values carry no QC sidecar: keep their existing inputs and
    # avoid making R2 retention depend on an additional evidence read.
    tables, has_cuff = _cvp_dbp_tables(tables, ctx) if ctx.concept_name == "cvp_qc" else (tables, False)
    merged, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    missing = pd.Series(np.nan, index=merged.index)
    arterial = pd.to_numeric(merged.get("dbp_invasive", missing), errors="coerce")
    cuff_only = has_cuff & arterial.isna() & pd.to_numeric(merged.get("dbp", missing), errors="coerce").notna()
    return _cvp_quality_result(merged, id_columns, index_column, ctx, arterial, cuff_only)


def _cvp_quality_result(
    data: pd.DataFrame,
    id_columns: list[str],
    index_column: Optional[str],
    ctx: ConceptCallbackContext,
    arterial: pd.Series,
    cuff_only: Optional[pd.Series] = None,
) -> ICUTable:
    """One hourly R2 rule for CVP and its QC companion across all databases.

    The 30--50 range, arterial proximity and isolated peaks are flags. Only
    values outside [-5, 50] are removed from the main value. SIC supplies its
    invasive diastolic item explicitly. Cuff-only DBP is identified separately
    from absent DBP and never enters the arterial-proximity comparison.
    """
    keep = id_columns + ([index_column] if index_column else [])
    if "cvp_raw" not in data:
        data = data.reindex(columns=keep + ["cvp_raw"]).iloc[:0]
    data = data.loc[pd.to_numeric(data["cvp_raw"], errors="coerce").notna()].copy()
    if keep:
        data = data.sort_values(keep)
    cvp = pd.to_numeric(data["cvp_raw"], errors="coerce")
    arterial = arterial.reindex(data.index)
    cuff_only = (
        pd.Series(False, index=data.index) if cuff_only is None
        else cuff_only.reindex(data.index, fill_value=False)
    )
    high = cvp.between(30, 50)
    if index_column and not data.empty:
        time = data[index_column]
        hours = (
            (time - time.min()) / pd.Timedelta(hours=1)
            if pd.api.types.is_datetime64_any_dtype(time) or pd.api.types.is_timedelta64_dtype(time)
            else pd.to_numeric(time, errors="coerce")
        )
        group = data.groupby(id_columns, sort=False) if id_columns else None
        prev_v = group["cvp_raw"].shift(1) if group is not None else cvp.shift(1)
        next_v = group["cvp_raw"].shift(-1) if group is not None else cvp.shift(-1)
        hours_s = pd.Series(hours.to_numpy(dtype=float), index=data.index)
        hgroup = hours_s.groupby([data[c] for c in id_columns], sort=False) if id_columns else None
        prev_t = hgroup.shift(1) if hgroup is not None else hours_s.shift(1)
        next_t = hgroup.shift(-1) if hgroup is not None else hours_s.shift(-1)
        prev_v = pd.to_numeric(prev_v, errors="coerce")
        next_v = pd.to_numeric(next_v, errors="coerce")
        near = (ge(hours_s - prev_t, 0.0) & le(hours_s - prev_t, 6.0)
                & ge(next_t - hours_s, 0.0) & le(next_t - hours_s, 6.0))
        spike = (
            high & near
            & prev_v.le(30) & next_v.le(30)
            & ge(cvp - np.maximum(prev_v, next_v), 10.0)
        ).fillna(False)
    else:
        spike = pd.Series(False, index=data.index)
    reason = pd.Series("", index=data.index, dtype="string")
    # Fixed flag vocabulary, never a Python callback per observation. Preserve
    # simultaneous reasons instead of hiding one artefact behind another.
    for mask, label in [
        (high, "high_30_to_50"),
        # Like a missing arterial value, a cuff-only DBP matters only where
        # the arterial check applies; an unflagged in-range hour stays "kept".
        (high & cuff_only, "cuff_dbp_only"),
        (high & arterial.isna() & ~cuff_only, "arterial_evidence_unavailable"),
        (high & lt((cvp - arterial).abs(), 10.0), "arterial_diastolic_match"),
        (spike, "isolated_spike"),
    ]:
        reason = reason.mask(mask, reason + "|" + label)
    reason = reason.str.lstrip("|").replace("", "kept")
    reason.loc[cvp.gt(50)] = "above_50"
    reason.loc[cvp.lt(-5)] = "below_minus_5"
    output = "cvp_qc" if ctx.concept_name == "cvp_qc" else "cvp"
    selected = pd.Series(True, index=data.index) if output == "cvp_qc" else cvp.between(-5, 50)
    out = data.loc[selected, keep].copy()
    out[output] = (reason if output == "cvp_qc" else cvp).loc[out.index]
    if str(getattr(getattr(ctx.data_source, "config", None), "name", "")) in {"sic", "sic_demo"}:
        # Preserve the existing SIC receipt. Other databases publish QC in its
        # companion table, avoiding redundant Python lists on large exports.
        out.attrs["sicdb_cvp_qc"] = {
            **{c: data[c].tolist() for c in keep},
            "cvp_raw": cvp.tolist(), "reason": reason.tolist(),
        }
    return _as_icutbl(
        out.reset_index(drop=True),
        id_columns=id_columns,
        index_column=index_column,
        value_column=output,
    )


def _callback_plateau_pressure(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Plateau pressure consistent with the same hour's PIP and PEEP.

    An end-inspiratory plateau lies between PEEP and the peak inspiratory
    pressure.  A charted plateau above PIP + 1 cmH2O or below PEEP is a
    mislabelled or mis-entered value and is dropped; one without a PIP or PEEP
    in that hour cannot be checked and is kept (2026-11-04 audit round 3, R3-18).
    """
    merged, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    keep = id_columns + ([index_column] if index_column else [])
    if merged.empty or "plateau_pres_raw" not in merged.columns:
        empty = merged[keep].copy() if all(c in merged.columns for c in keep) else pd.DataFrame(columns=keep)
        empty["plateau_pres"] = pd.Series(dtype="float64")
        return _as_icutbl(empty, id_columns=id_columns, index_column=index_column, value_column="plateau_pres")

    plateau = pd.to_numeric(merged["plateau_pres_raw"], errors="coerce")
    pip = pd.to_numeric(merged.get("pip", pd.Series(np.nan, index=merged.index)), errors="coerce")
    peep = pd.to_numeric(merged.get("peep", pd.Series(np.nan, index=merged.index)), errors="coerce")
    implausible = plateau.gt(pip + 1).fillna(False) | plateau.lt(peep).fillna(False)
    out = merged.loc[plateau.notna() & ~implausible, keep].copy()
    out["plateau_pres"] = plateau[out.index]
    return _as_icutbl(
        out.reset_index(drop=True),
        id_columns=id_columns,
        index_column=index_column,
        value_column="plateau_pres",
    )


def _callback_pulse_pressure(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Derived concept: arterial pulse pressure = SBP - DBP (mmHg).

    Inputs are ``sbp`` and ``dbp`` (paired vitals, typically recorded at
    the same timestamp). Rows missing either component are dropped.
    Values outside a permissive physiological window are filtered.

    Normal range: 30-50 mmHg. Narrow pulse pressure (<25) suggests
    cardiogenic shock, tamponade, or severe hypovolemia; wide pulse
    pressure (>60) suggests aortic regurgitation, sepsis vasoplegia,
    or anemia.
    """
    merged, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="inner")
    if merged.empty:
        keep = id_columns + ([index_column] if index_column else [])
        empty = merged[keep].copy() if all(c in merged.columns for c in keep) else pd.DataFrame(columns=keep)
        empty["pulse_pressure"] = pd.Series(dtype="float64")
        return _as_icutbl(
            empty,
            id_columns=id_columns,
            index_column=index_column,
            value_column="pulse_pressure",
        )

    sbp = pd.to_numeric(merged["sbp"], errors="coerce")
    dbp = pd.to_numeric(merged["dbp"], errors="coerce")
    pp = sbp - dbp

    keep = id_columns + ([index_column] if index_column else [])
    out = merged[keep].copy()
    out["pulse_pressure"] = pp
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["pulse_pressure"])
    # Permissive physiological filter; extreme but plausible values kept
    # (very narrow PP in shock, very wide PP in severe AR).
    out = out[(out["pulse_pressure"] >= 0) & (out["pulse_pressure"] <= 200)]

    return _as_icutbl(
        out.reset_index(drop=True),
        id_columns=id_columns,
        index_column=index_column,
        value_column="pulse_pressure",
    )


def _callback_avpu(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    gcs_tbl = _ensure_time_index(tables["gcs"])
    df = gcs_tbl.data.copy()
    idx_cols = gcs_tbl.id_columns + ([gcs_tbl.index_column] if gcs_tbl.index_column else [])
    preferred_order = [
        gcs_tbl.value_column,
        "gcs",
        "gcs_min",
        "gcs_total",
        "gcs_sum",
    ]
    score_col = next(
        (
            col
            for col in preferred_order
            if isinstance(col, str) and col in df.columns
        ),
        None,
    )
    if score_col is None:
        candidates = [col for col in df.columns if col.startswith("gcs")]
        score_col = candidates[0] if candidates else None
    if score_col is None:
        frame = pd.DataFrame(columns=idx_cols + ["avpu"])
        return _as_icutbl(
            frame,
            id_columns=gcs_tbl.id_columns,
            index_column=gcs_tbl.index_column,
            value_column="avpu",
        )
    column_data = df[score_col]
    if isinstance(column_data, pd.DataFrame):
        column_data = column_data.iloc[:, 0]
    scores = pd.to_numeric(column_data, errors="coerce")

    def score_to_avpu(value: float) -> str | None:
        if pd.isna(value):
            return None
        # R ricu: findInterval(x, c(2, 3, 9, 13, 15), left.open=TRUE)
        # (2,3] -> U, (3,9] -> P, (9,13] -> V, (13,15] -> A, else NA
        if value <= 2:
            return None
        if value <= 3:
            return "U"
        if value <= 9:
            return "P"
        if value <= 13:
            return "V"
        if value <= 15:
            return "A"
        return None

    avpu = scores.map(score_to_avpu)
    result = pd.DataFrame(index=df.index)
    for col in gcs_tbl.id_columns:
        if col in df.columns:
            result[col] = df[col]
    if gcs_tbl.index_column and gcs_tbl.index_column in df.columns:
        result[gcs_tbl.index_column] = df[gcs_tbl.index_column]
    result["avpu"] = avpu
    result = result.dropna(subset=["avpu"])

    return _as_icutbl(
        result.reset_index(drop=True),
        id_columns=gcs_tbl.id_columns,
        index_column=gcs_tbl.index_column,
        value_column="avpu",
    )

def _callback_norepi_equiv(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    factors = {
        "epi_rate": 1.0,
        "norepi_rate": 1.0,
        "dopa_rate": 1 / 150.0,
        "adh_rate": 1 / 0.4,
        "phn_rate": 1 / 10.0,
    }

    relevant_tables = {name: tbl for name, tbl in tables.items() if name in factors}
    schema_tables = relevant_tables if relevant_tables else tables

    id_columns, index_column, converted = _assert_shared_schema(
        schema_tables,
        ctx=ctx,
        convert_ids=True,
    )

    if converted:
        schema_tables = converted

    tables_to_use = {name: schema_tables[name] for name in factors if name in schema_tables}

    key_cols = id_columns + ([index_column] if index_column else [])
    scaled_frames: List[pd.DataFrame] = []

    for name, factor in factors.items():
        table = tables_to_use.get(name)
        if table is None or table.data.empty:
            continue

        frame = table.data.copy()
        value_col = table.value_column or name
        if value_col not in frame.columns and name in frame.columns:
            value_col = name
        elif value_col not in frame.columns:
            key_set = set(key_cols)
            fallback_cols = [col for col in frame.columns if col not in key_set]
            value_col = fallback_cols[0] if fallback_cols else None

        if value_col is None or value_col not in frame.columns:
            continue

        numeric = pd.to_numeric(frame[value_col], errors="coerce") * factor
        if key_cols:
            missing_keys = [col for col in key_cols if col not in frame.columns]
            for col in missing_keys:
                frame[col] = np.nan
            out = frame[key_cols].copy()
        else:
            out = pd.DataFrame(index=frame.index)

        out["norepi_equiv"] = numeric
        out = out.dropna(subset=["norepi_equiv"])
        if not out.empty:
            scaled_frames.append(out)

    if not scaled_frames:
        empty_cols = key_cols + ["norepi_equiv"]
        empty = pd.DataFrame(columns=empty_cols)
        return _as_icutbl(empty, id_columns=id_columns, index_column=index_column, value_column="norepi_equiv")

    combined = pd.concat(scaled_frames, ignore_index=True)

    # 2026-09-18 v6: sum (not median) across co-administered vasopressors.
    # Norepinephrine equivalents are additive potency: total effect = sum of
    # scaled doses. Median systematically understages multi-drug shock (e.g.
    # norepi 0.2 + epi 0.2 + adh 0.04 -> scaled 0.2+0.2+0.1=0.5 sum vs 0.2
    # median). R ricu median applies to repeated measures of ONE concept, not
    # to potency summation across DIFFERENT drugs. SOFA cardio is unaffected:
    # it consumes max dose companions, *60 qualification and MAP, never NEE.
    if key_cols:
        aggregated = exact_groupby_sum(combined, key_cols, "norepi_equiv", sort=True)
        aggregated = aggregated.sort_values(key_cols).reset_index(drop=True)
    else:
        aggregated = pd.DataFrame({"norepi_equiv": [combined["norepi_equiv"].sum()]})

    return _as_icutbl(
        aggregated,
        id_columns=id_columns,
        index_column=index_column,
        value_column="norepi_equiv",
    )

def _callback_sofa_component(
    func: Callable[..., pd.Series],
    *,
    value_dtype: str = "float64",
) -> CallbackFn:
    def wrapper(tables: Dict[str, ICUTable], ctx: ConceptCallbackContext) -> ICUTable:
        # Some SOFA components (cardio variants) rely on auxiliary concepts such as
        # ``vaso_ind`` to determine when vasopressor rates should be zeroed out.
        # The recursive dictionary only lists the direct rate concepts as
        # ``sub_concepts``, so the callback would never receive the indicator and
        # our forward-fill logic would keep vasopressors active forever.  Fetch the
        # optional dependency lazily via the resolver so we can preserve the
        # original merge behavior when the indicator is available.
        # NOTE: R ricu's sofa_cardio does NOT merge vaso_ind into the score data.
        # vaso_ind is listed in depends_on only for dependency ordering.
        # The scoring function uses only the concepts field: map, dopa60, norepi60, dobu60, epi60.
        # We explicitly remove vaso_ind from tables if present.
        from .dose_rate_sofa import cardio_max_tables

        tables = cardio_max_tables(tables, ctx)
        tables.pop("vaso_ind", None)
        # CRITICAL: For single concept (sofa_single type), ricu_code's collect_dots returns the data directly
        # For multiple concepts, use outer join (replicates R ricu merge_dat = TRUE)
        # In ricu_code: sofa_single("plt", "sofa_coag", fun) -> collect_dots("plt", .
        # Then: dat[, c("sofa_coag") := fun(get("plt"))] -> rm_cols(dat, "plt", by_ref = TRUE)
        if len(tables) == 1:
            # Single concept: directly use the table data (replicates collect_dots for single concept)
            sub_name, table = next(iter(tables.items()))  # sub_name is the sub-concept name (e.g., "plt")
            data = table.data.copy()
            id_columns = list(table.id_columns)
            index_column = table.index_column
            
            # The value column should be the sub-concept name (e.g., "plt")
            # Ensure it's named correctly for the callback function
            value_col = table.value_column or sub_name
            if value_col not in data.columns:
                # Try to find the value column (first non-key column)
                key_cols = id_columns + ([index_column] if index_column else [])
                matching_cols = [c for c in data.columns if c not in key_cols]
                if matching_cols:
                    value_col = matching_cols[0]
            
            # Rename value column to sub-concept name for callback function lookup
            if value_col != sub_name and value_col in data.columns:
                data = data.rename(columns={value_col: sub_name})
        else:
            # Multiple concepts: merge with outer join. Urine receipts remain
            # attached to the parent value rather than independent loads.
            sidecars = None
            if ctx.concept_name == "sofa2_renal":
                sidecars = {
                    name: [col for col in [*urine_evidence_columns(name), f"{name}_assessment_covered_h"] if col in table.data]
                    for name, table in tables.items() if name in {"uo_6h", "uo_12h", "uo_24h"}
                }
            elif ctx.concept_name == "sofa_renal" and "urine24" in tables:
                sidecars = {"urine24": [col for col in ("urine24_est",) if col in tables["urine24"].data]}
            data, id_columns, index_column = _merge_tables(
                tables, ctx=ctx, how="outer", sidecar_columns=sidecars,
            )
        
        if data.empty:
            cols = id_columns + ([index_column] if index_column else []) + [
                ctx.concept_name
            ]
            if ctx.concept_name in SOFA2_COMPONENT_NAMES:
                cols.extend(
                    [
                        f"{ctx.concept_name}_observed",
                        f"{ctx.concept_name}_available",
                    ]
                )
            # Empty scores still declare a numeric value type; otherwise
            # merged all-missing components become object/None in pandas 3.
            frame = pd.DataFrame(columns=cols).astype({
                name: value_dtype if name == ctx.concept_name else "int8"
                for name in cols if name not in id_columns and name != index_column
            })
            return _as_icutbl(
                frame,
                id_columns=id_columns,
                index_column=index_column,
                value_column=ctx.concept_name,
            )

        # 🚀 PERF: Skip sort here — scoring functions are per-row operations (thresholds),
        # don't depend on order. fill_gaps in _callback_sofa_score will sort later.

        # NOTE: R ricu's sofa_cardio does NOT forward-fill vasopressor values.
        # It simply merges the data and calculates scores directly.
        # Forward-fill was incorrectly added here which caused vasopressor values
        # to persist beyond the end of infusion, inflating SOFA scores.
        # Removed forward-fill to match R ricu behavior.

        # Extract data from merged DataFrame
        # The data DataFrame already has columns from all tables merged by key columns
        kwargs = {}
        for name, table in tables.items():
            if name == "vaso_ind":
                continue  # indicator is only used to zero rates, not passed to score function
            # Try to find the column in merged data
            # First try the concept name (after _merge_tables renaming)
            col_name = name
            if col_name not in data.columns:
                # If not found, try the table's value_column
                col_name = table.value_column or name
            if col_name not in data.columns:
                # If still not found, try variations (e.g., "gcs_min" if name is "gcs")
                # Check for columns that start with the concept name
                matching_cols = [c for c in data.columns if c.startswith(name + '_') or c == name]
                if matching_cols:
                    # Prefer exact match, then min aggregation (for gcs, use gcs_min)
                    if name in matching_cols:
                        col_name = name
                    elif any('min' in c for c in matching_cols):
                        # For concepts like gcs, prefer gcs_min over gcs_any
                        min_cols = [c for c in matching_cols if 'min' in c]
                        col_name = min_cols[0]  # Take first min column
                    else:
                        col_name = matching_cols[0]
                else:
                    # If no matching columns found, keep col_name as name (will fail later)
                    pass
            
            if col_name in data.columns:
                # Extract the column as a Series
                col_data = data[col_name]
                if name == "delirium_tx_evidence" and ctx.concept_name in {
                    "sofa2_cns",
                    "sofa2_cns_proxy_sensitivity",
                    "sofa2_cns_ascertainment",
                    "sofa2_cns_delirium_tx_ascertainment",
                }:
                    kwargs[name] = (
                        col_data.astype("string")
                        if isinstance(col_data, pd.Series)
                        else pd.Series(col_data, dtype="string")
                    )
                    continue
                if name == "ecmo_indication" and ctx.concept_name in {
                    "sofa2_resp",
                    "sofa2_cardio",
                }:
                    kwargs[name] = (
                        col_data.astype("string")
                        if isinstance(col_data, pd.Series)
                        else pd.Series(col_data, dtype="string")
                    )
                    continue
                # Ensure it's a Series before converting to numeric
                if isinstance(col_data, pd.Series):
                    kwargs[name] = pd.to_numeric(col_data, errors="coerce")
                elif isinstance(col_data, pd.DataFrame):
                    # If it's a DataFrame (shouldn't happen), take first column
                    kwargs[name] = pd.to_numeric(col_data.iloc[:, 0], errors="coerce")
                else:
                    # Convert to Series first
                    kwargs[name] = pd.to_numeric(pd.Series(col_data), errors="coerce")
            else:
                # For optional parameters (like vasopressors in sofa_cardio, urine24 in sofa_renal), 
                # if the column is missing and all values would be NaN, pass None instead
                # This allows the callback function to handle missing data correctly
                # For sofa_cardio, missing vasopressors should be None (will be filled with 0 in callback)
                # For sofa_renal, missing urine24 should be None (will be handled as optional parameter)
                # For required parameters (like map in sofa_cardio, crea in sofa_renal), create NaN Series to preserve time points
                if ctx.concept_name == 'sofa_cardio' and name in ['dopa60', 'norepi60', 'dobu60', 'epi60']:
                    # Optional vasopressor parameters - pass None
                    kwargs[name] = None
                elif ctx.concept_name == 'sofa2_cardio' and name in ['dopa60', 'norepi60', 'dobu60', 'epi60', 'other_vaso', 'mech_circ_support', 'ecmo', 'ecmo_indication']:
                    # SOFA-2 optional vasopressor/support parameters - pass None
                    kwargs[name] = None
                elif ctx.concept_name == 'sofa_renal' and name == 'urine24':
                    # Optional urine24 parameter - pass None
                    kwargs[name] = None
                elif ctx.concept_name == 'sofa2_renal' and name in ['uo_6h', 'uo_12h', 'uo_24h', 'rrt', 'rrt_criteria', 'rrt_episode_active', 'rrt_nonrenal_only', 'potassium', 'ph', 'bicarb']:
                    # SOFA-2 renal optional parameters - pass None
                    kwargs[name] = None
                elif ctx.concept_name == 'sofa2_resp' and name in ['spo2', 'fio2', 'adv_resp', 'ecmo', 'ecmo_indication', 'support_unavailable_or_ceiling', 'oxygenation_sustained_1h']:
                    # SOFA-2 respiratory optional parameters - pass None
                    kwargs[name] = None
                elif ctx.concept_name in {
                    'sofa2_cns',
                    'sofa2_cns_proxy_sensitivity',
                    'sofa2_cns_ascertainment',
                    'sofa2_cns_delirium_tx_ascertainment',
                } and name in [
                    'delirium_tx_proxy',
                    'delirium_tx_evidence',
                    'delirium_tx',
                    'delirium_positive',
                    'motor_response',
                    'sedated_gcs',
                    'pre_sedation_gcs',
                    'sedated',
                ]:
                    # SOFA-2 CNS optional parameters - pass None
                    kwargs[name] = None
                else:
                    # Required parameters - create Series with NaN to preserve time points
                    kwargs[name] = pd.Series(np.nan, index=data.index, dtype=float)
        
        if ctx.concept_name == "sofa_renal":
            kwargs["urine24_est"] = data.get("urine24_est")

        if ctx.concept_name == "sofa2_renal":
            # Assessment values and their complete-window evidence travel together.
            # Legacy descriptive rolling averages are never sufficient evidence.
            for name in ("uo_6h", "uo_12h", "uo_24h"):
                if name in kwargs:
                    kwargs[name] = data.get(f"{name}_assessment_rate", pd.Series(np.nan, index=data.index))
                kwargs[f"{name}_covered_h"] = data.get(f"{name}_assessment_covered_h", data.get(f"{name}_covered_h"))
            kwargs["oliguria_gt6h"] = data.get("uo_6h_oliguria_gt6h")

        # Call function with kwargs - add special handling for functions that require positional args
        try:
            # Special handling for sofa_renal and sofa2_renal which require 'crea' as positional arg
            if ctx.concept_name in ['sofa_renal', 'sofa2_renal']:
                if 'crea' in kwargs:
                    func_kwargs = kwargs.copy()
                    crea_arg = func_kwargs.pop('crea')
                    result = func(crea_arg, **func_kwargs)
                else:
                    # For sofa_renal/sofa2_renal, if crea is missing, create an empty NaN series
                    # This can happen when patients have no creatinine measurements
                    logger.warning(
                        f"SOFA component '{ctx.concept_name}' has no creatinine data. "
                        f"Returning empty result."
                    )
                    if data is not None and not data.empty and index_column:
                        result = pd.Series([], dtype=float, name=ctx.concept_name)
                    else:
                        result = pd.Series([], name=ctx.concept_name, dtype=float)
            else:
                result = func(**kwargs)
        except TypeError as e:
            if "unsupported operand type" in str(e) and "NoneType" in str(e):
                # Handle the case where callback functions receive None values due to missing data sources
                # This happens when concepts don't have mappings for the current database
                data_source = getattr(ctx, "data_source", None)
                config = getattr(data_source, "config", None)
                logger.warning(
                    f"SOFA component '{ctx.concept_name}' encountered missing data for database "
                    f"{getattr(config, 'name', 'unknown')}. Returning missing values."
                )

                # Missing dependencies are not evidence of a zero organ score.
                if data is not None and not data.empty and index_column:
                    result = pd.Series(np.nan, index=data.index, name=ctx.concept_name)
                    result.attrs["assessment_reason"] = "missing_callback_dependency"
                else:
                    # Fallback: create empty series with concept name
                    result = pd.Series([], name=ctx.concept_name, dtype=float)
            else:
                # Re-raise other TypeError exceptions
                raise e
        # Ensure result has the same index as data for assignment
        if isinstance(result, pd.Series):
            # Align index with data
            if not result.index.equals(data.index):
                result = result.reindex(data.index)
        
        # NOTE: ricu uses merge(all=TRUE) which produces all time points from both tables.
        # Even if urine24 values are NA, the time points are preserved in the merged result.
        # We should NOT filter based on NA values - the outer merge handles this correctly.
        # The sofa_renal score at those time points will be 0 (based on available data).
        
        # For optional parameters (like urine24 in sofa_renal), ensure they are None if all NaN
        # This replicates R ricu's behavior where missing optional params are treated as NULL
        # Handle optional parameters correctly - convert all-NaN Series to None
        if ctx.concept_name == 'sofa_renal' and 'urine24' in kwargs:
            # If urine24 is all NaN or None, remove it from kwargs and call again
            urine24_val = kwargs['urine24']
            if urine24_val is None:
                # Already None, call without it
                kwargs_no_urine = {k: v for k, v in kwargs.items() if k != 'urine24'}
                result = func(**kwargs_no_urine)
                if isinstance(result, pd.Series) and not result.index.equals(data.index):
                    result = result.reindex(data.index)
            elif isinstance(urine24_val, pd.Series) and urine24_val.isna().all():
                # All NaN, remove from kwargs and call again
                kwargs_no_urine = {k: v for k, v in kwargs.items() if k != 'urine24'}
                result = func(**kwargs_no_urine)
                if isinstance(result, pd.Series) and not result.index.equals(data.index):
                    result = result.reindex(data.index)
        
        receipts = None
        if ctx.concept_name in SOFA2_COMPONENT_NAMES:
            receipts = sofa2_component_evidence(
                ctx.concept_name,
                index=data.index,
                **kwargs,
            )

        # CRITICAL: Replicate ricu_code's rm_cols behavior - remove input concept columns
        # In ricu_code: rm_cols(dat, cnc, by_ref = TRUE) removes the input concept columns
        # Keep only ID columns, time column, and the result column
        cols_to_remove = [name for name in tables.keys() if name in data.columns]
        if cols_to_remove:
            data = data.drop(columns=cols_to_remove)
        
        data[ctx.concept_name] = result
        receipt_cols: list[str] = []
        if receipts is not None:
            receipt_cols = list(receipts.columns)
            for receipt_col in receipt_cols:
                data[receipt_col] = receipts[receipt_col]
        
        cols = (
            id_columns
            + ([index_column] if index_column else [])
            + [ctx.concept_name]
            + receipt_cols
        )
        frame = data[cols]
        
        # Remove duplicate timestamps (can occur when merging tables with outer join
        # or when raw data has multiple records at same timestamp)
        # Keep first occurrence for each (admissionid, measuredat) pair
        dedup_cols = list(id_columns) + ([index_column] if index_column else [])
        frame = frame.drop_duplicates(subset=dedup_cols, keep='first')
        
        return _as_icutbl(frame.reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column=ctx.concept_name)

    return wrapper


def _callback_delirium_tx_alias(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Expose the deprecated ``delirium_tx`` name without strengthening it."""

    source = tables.get("delirium_tx_proxy")
    if source is None:
        return _as_icutbl(
            pd.DataFrame(columns=[ctx.concept_name]),
            id_columns=[],
            index_column=None,
            value_column=ctx.concept_name,
        )
    frame = source.data.copy()
    value_col = source.value_column or "delirium_tx_proxy"
    if value_col in frame.columns:
        frame = frame.rename(columns={value_col: ctx.concept_name})
    elif "delirium_tx_proxy" in frame.columns:
        frame = frame.rename(columns={"delirium_tx_proxy": ctx.concept_name})
    return _as_icutbl(
        frame,
        id_columns=list(source.id_columns),
        index_column=source.index_column,
        value_column=ctx.concept_name,
    )


def _callback_delirium_tx_evidence(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Derive honest evidence states from the currently mapped proxy.

    Existing database mappings identify candidate medication exposure but do
    not carry an attributable indication.  They can therefore emit only
    ``proxy_only`` for positive rows.  A false or absent sparse event cannot be
    upgraded to ``not_detected`` without an explicit source/time coverage
    receipt and remains ``unavailable``.
    """

    source = tables.get("delirium_tx_proxy")
    if source is None:
        return _as_icutbl(
            pd.DataFrame(columns=[ctx.concept_name]),
            id_columns=[],
            index_column=None,
            value_column=ctx.concept_name,
        )
    frame = source.data.copy()
    value_col = source.value_column or "delirium_tx_proxy"
    if value_col not in frame.columns and "delirium_tx_proxy" in frame.columns:
        value_col = "delirium_tx_proxy"
    proxy = (
        frame[value_col].fillna(False).astype(bool)
        if value_col in frame.columns
        else pd.Series(False, index=frame.index)
    )
    frame[ctx.concept_name] = pd.Series(
        np.where(proxy, "proxy_only", "unavailable"),
        index=frame.index,
        dtype="string",
    )
    if value_col in frame.columns and value_col != ctx.concept_name:
        frame = frame.drop(columns=[value_col])
    return _as_icutbl(
        frame,
        id_columns=list(source.id_columns),
        index_column=source.index_column,
        value_column=ctx.concept_name,
    )


def _expand_wintbl_to_hourly(
    vent_df, vent_id_cols, start_col, dur_col, time_col_name, *, interval_hours=1.0
):
    """Expand WinTbl vent_ind data onto hourly or explicitly requested cells.
    
    Replaces iterrows() loop with numpy vectorized operations.
    Each window covers cells overlapping [start, start + dur), with dur in
    hours. An exact stop never adds a cell. vent_ind writes its
    window durations in hours; dividing them by 60 again shrank every window
    to its first hour (2026-11-04 audit round 3, section 4).
    """
    from ..table.duration import get_dur_var_unit, resolve_dur_var_hours

    if vent_df.empty:
        return pd.DataFrame(columns=list(vent_id_cols) + [time_col_name, 'vent_ind'])
    
    starts = pd.to_numeric(vent_df[start_col], errors='coerce').values
    if dur_col not in vent_df.columns:
        durs = np.zeros(len(vent_df))
    elif get_dur_var_unit(vent_df) is None and not pd.api.types.is_timedelta64_dtype(vent_df[dur_col]):
        durs = pd.to_numeric(vent_df[dur_col], errors='coerce').fillna(0).values
    else:
        durs = resolve_dur_var_hours(vent_df, column=dur_col, concept="vent_ind").fillna(0).values
    
    from .window_expansion import expand_wintbl_vectorized

    work = vent_df[list(vent_id_cols)].copy()
    work[time_col_name], work["_duration_hours"] = starts, durs
    result = expand_wintbl_vectorized(
        work, idx_col=time_col_name, dur_col="_duration_hours",
        id_cols=list(vent_id_cols), value_columns=[], interval_hours=interval_hours,
    )
    result['vent_ind'] = True
    # Aggregate by id + time (any=True for overlapping windows)
    group_cols = [c for c in list(vent_id_cols) + [time_col_name] if c in result.columns]
    result = result.groupby(group_cols, as_index=False).agg({'vent_ind': 'any'})
    return result


def _callback_sofa_resp(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate respiratory SOFA component with vent_ind expansion.
    
    Replicates R ricu's sofa_resp logic exactly:
      dat <- merge(dat[[pafi_var]], expand(dat[[vent_var]], aggregate = "any"), all = TRUE)
      dat <- dat[is_true(get(pafi_var) < 200) & !is_true(get(vent_var)), c(pafi_var) := 200]
      dat <- dat[, c("sofa_resp") := score_calc(get(pafi_var))]
    
    Key points:
    1. expand() only expands vent_ind windows to hourly points WITHIN the window
    2. merge(all=TRUE) is a full outer join
    3. Adjust: pafi < 200 and NOT ventilated → set pafi = 200
    4. score_calc uses is_true() so NA pafi → score 0
    """
    pafi_tbl = tables.get("pafi")
    vent_tbl = tables.get("vent_ind")
    
    if pafi_tbl is None:
        raise ValueError("sofa_resp requires 'pafi' concept")
    if vent_tbl is None:
        raise ValueError("sofa_resp requires 'vent_ind' concept")
    
    # Get pafi data - this provides the base timeline
    pafi_df = pafi_tbl.data.copy()
    pafi_index = pafi_tbl.index_column or "charttime"
    
    # Detect ID columns
    id_columns = pafi_tbl.id_columns if hasattr(pafi_tbl, 'id_columns') and pafi_tbl.id_columns else []
    if not id_columns:
        id_columns = [c for c in pafi_df.columns if c in ['stay_id', 'patientunitstayid', 'admissionid', 'patientid', 'icustay_id', 'CaseID']]
    
    # Find pafi value column
    if 'pafi' not in pafi_df.columns:
        for col in pafi_df.columns:
            if col not in id_columns and col != pafi_index and 'pafi' in col.lower():
                pafi_df = pafi_df.rename(columns={col: 'pafi'})
                break
        else:
            # Fallback: use first non-id, non-index column
            for col in pafi_df.columns:
                if col not in id_columns and col != pafi_index:
                    pafi_df = pafi_df.rename(columns={col: 'pafi'})
                    break
    
    # Ensure numeric pafi. A PaO2 or FiO2 without its partner carries P/F
    # missing (missing_fio2 provenance); ricu's pafi() has no row there, so
    # only a ventilation hour may score 0 without a ratio.
    pafi_df['pafi'] = pd.to_numeric(pafi_df['pafi'], errors='coerce')
    preserve_grid = ctx.kwargs.get('_preserve_sofa_score_grid', False)
    if not preserve_grid:
        pafi_df = pafi_df[pafi_df['pafi'].notna()]

    # Expand vent_ind WinTbl to hourly points WITHIN windows only (vectorized)
    if isinstance(vent_tbl, WinTbl):
        vent_df = vent_tbl.data.copy()
        vent_id_cols = vent_tbl.id_vars if hasattr(vent_tbl, 'id_vars') else id_columns
        start_col = vent_tbl.index_var if hasattr(vent_tbl, 'index_var') else "starttime"
        dur_col = vent_tbl.dur_var if hasattr(vent_tbl, 'dur_var') else "dur_var"
        
        vent_df = _expand_wintbl_to_hourly(vent_df, vent_id_cols, start_col, dur_col, pafi_index)
    else:
        vent_df = vent_tbl.data.copy()
        vent_index = vent_tbl.index_column if hasattr(vent_tbl, 'index_column') and vent_tbl.index_column else pafi_index
        # Rename vent index to match pafi
        if vent_index != pafi_index and vent_index in vent_df.columns:
            vent_df = vent_df.rename(columns={vent_index: pafi_index})
        # Find vent_ind column
        if 'vent_ind' not in vent_df.columns:
            for col in vent_df.columns:
                if col not in id_columns and col != pafi_index:
                    vent_df = vent_df.rename(columns={col: 'vent_ind'})
                    break
    
    # Merge with full outer join (R: merge(..., all=TRUE))
    merge_cols = [c for c in id_columns if c in vent_df.columns and c in pafi_df.columns] + [pafi_index]
    merge_cols = [c for c in merge_cols if c in vent_df.columns and c in pafi_df.columns]
    
    if merge_cols:
        result = pd.merge(pafi_df, vent_df, on=merge_cols, how='outer')
    else:
        result = pd.merge(pafi_df, vent_df, on=[pafi_index], how='outer')
    
    # Fill NaN vent_ind with False (not ventilated)
    result['vent_ind'] = pd.Series(
        pd.array(result['vent_ind'], dtype='boolean').fillna(False).to_numpy(dtype=bool),
        index=result.index,
    )
    
    # R ricu adjustment: if pafi < 200 and NOT ventilated, set pafi = 200
    # This limits score to max 2 for non-ventilated patients
    # R: dat[is_true(get(pafi_var) < 200) & !is_true(get(vent_var)), c(pafi_var) := 200]
    # P/F is 100 * PaO2 / FiO2: decide the decimal cut-offs as written
    # (utils.thresholds; a deviation from ricu's plain double comparison).
    adj_mask = lt(result['pafi'], 200) & (~result['vent_ind'])
    # is_true(pafi < 200) returns False for NA, so NA pafi is not adjusted
    adj_mask = adj_mask.fillna(False)
    result.loc[adj_mask, 'pafi'] = 200.0
    
    # R ricu score_calc using is_true() — NA pafi → all is_true checks FALSE → score 0
    pafi_vals = result['pafi']
    score = pd.Series(0, index=result.index, dtype="Int64")
    score = score.where(~lt(pafi_vals, 400).fillna(False), 1)
    score = score.where(~lt(pafi_vals, 300).fillna(False), 2)
    score = score.where(~lt(pafi_vals, 200).fillna(False), 3)
    score = score.where(~lt(pafi_vals, 100).fillna(False), 4)
    if preserve_grid:
        # Keep unmatched P/F keys only as full-score grid anchors. B1 still
        # forbids a respiratory score without either P/F or ventilation.
        score = score.where(result['pafi'].notna() | result['vent_ind'])
    result['sofa_resp'] = score
    
    # Select output columns
    output_cols = [c for c in id_columns if c in result.columns] + [pafi_index, 'sofa_resp']
    result = result[output_cols].reset_index(drop=True)
    
    return _as_icutbl(result, id_columns=id_columns, index_column=pafi_index, value_column="sofa_resp")

def _callback_sofa_score(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate SOFA score with sliding window support.
    
    Replicates R ricu's sofa_score logic exactly:
    1. Collect all component data with merge_dat = TRUE
    2. Fill gaps: res <- fill_gaps(dat)
    3. Apply sliding window: slide(res, !!expr, before = win_length, full_window = FALSE)
    4. Calculate total: rowSums(.SD, na.rm = TRUE)
    5. Optionally keep components or remove them
    
    Args:
        tables: Dictionary of input tables (SOFA components)
        ctx: Callback context with optional parameters:
            - win_length: Sliding window duration (default: 24 hours)
            - worst_val_fun: Aggregation function ('max', 'min', or callable, default: 'max')
            - keep_components: Whether to keep individual components (default: False)
            - full_window: Whether to require full window (default: False)
    
    Returns:
        ICUTable with SOFA scores
    """
    from ..io.ts_utils import slide, fill_gaps, hours
    
    data, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + ["sofa"]
        return _as_icutbl(pd.DataFrame(columns=cols).astype({"sofa": "float64"}), id_columns=id_columns, index_column=index_column, value_column="sofa")

    # Get parameters from context
    win_length = ctx.kwargs.get('win_length', hours(24))
    worst_val_fun = ctx.kwargs.get('worst_val_fun', 'max')
    keep_components = ctx.kwargs.get('keep_components', False)
    full_window = ctx.kwargs.get('full_window', False)
    
    # 🚀 优化：使用字符串而非函数对象，配合 slide 内的直接 max/min 调用
    # R ricu uses max_or_na by default, which returns NA if all values are NA
    if worst_val_fun == 'max':
        worst_val_fun = 'max_or_na'  # ✅ 使用字符串
    elif worst_val_fun == 'min':
        worst_val_fun = 'min_or_na'  # ✅ 使用字符串
    
    # Convert timedelta to pd.Timedelta if needed
    if win_length is None:
        win_length = hours(24)  # Default to 24 hours if None
    elif hasattr(win_length, 'total_seconds'):  # datetime.timedelta
        win_length = pd.Timedelta(win_length)

    # SOFA components
    required = ["sofa_resp", "sofa_coag", "sofa_liver", "sofa_cardio", "sofa_cns", "sofa_renal"]

    # Ensure all components exist with proper missing data handling
    for name in required:
        data[name] = data.get(name, np.nan)
    
    # Fill gaps on the requested interval; the median observed spacing is
    # only a fallback (R4-064).
    _, sofa_before = _score_grid_and_window(None, ctx, win_length)
    if index_column and index_column in data.columns:
        id_cols_to_group = list(id_columns) if id_columns else []
        data = data.sort_values(list(id_columns) + [index_column] if id_columns else [index_column])
        
        # 🚀 Vectorized interval inference (replaces per-patient loop)
        # cProfile: old per-patient loop contributed ~2s for 5000 patients
        if id_cols_to_group and len(data) > 1:
            _diffs = data.groupby(id_cols_to_group, sort=False)[index_column].diff().dropna()
            if pd.api.types.is_numeric_dtype(_diffs):
                _pos = _diffs[_diffs > 0]
            else:
                _pos = _diffs[_diffs > pd.Timedelta(0)]
            if len(_pos) > 0:
                interval, sofa_before = _score_grid_and_window(None, ctx, win_length)

                # fill_gaps takes absolute start/end limits; the end is not
                # a duration (2026-11-04 audit round 4, R4-063).
                limits_df = _compose_fill_limits(data, id_cols_to_group, index_column, ctx)
                data = fill_gaps(
                    data,
                    id_cols=id_cols_to_group,
                    index_col=index_column,
                    interval=interval,
                    limits=limits_df,
                    method="none",
                )
                # 🚀 fill_gaps fast path returns sorted data, skip redundant sort
        
        # R ricu's sofa_score does NOT apply any LOCF to components.
        # The 24h sliding window (slide with max_or_na) naturally handles gaps:
        # - If data exists within the 24h window → max value is used
        # - If no data in the 24h window → NA → treated as 0 in rowSums
        # GCS has a 6h LOCF applied in its own callback (gcs), not here.
        
        # Apply sliding window to each component (replicates R ricu slide)
        agg_dict = {}
        for comp in required:
            if comp in data.columns:
                agg_dict[comp] = worst_val_fun
        
        # Apply slide over the last 24 cells (R4-009)
        if agg_dict:
            data = slide(
                data,
                list(id_columns),
                index_column,
                before=sofa_before,
                after=pd.Timedelta(0),
                agg_func=agg_dict,
                full_window=full_window,
                _pre_sorted=True,  # 🚀 data already sorted by fill_gaps
            )
    
    # Calculate total SOFA score (replicates R ricu rowSums(.SD, na.rm = TRUE))
    # R's na.rm=TRUE means skip NA, NOT fill with 0
    # sum(axis=1, skipna=True) matches R behavior: only sum non-NA values
    data["sofa"] = data[required].sum(axis=1, skipna=True)
    
    # Select output columns
    if keep_components:
        cols = id_columns + ([index_column] if index_column else []) + required + ["sofa"]
    else:
        cols = id_columns + ([index_column] if index_column else []) + ["sofa"]
    
    # Filter to existing columns
    cols = [c for c in cols if c in data.columns]
    frame = data[cols]
    
    return _as_icutbl(frame.reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column="sofa")

def _callback_sofa2_score(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Aggregate SOFA-2 evidence within the SOFA-1 window policy.

    Default carry is the last 24 hourly cells, t-23..t, through ``slide``.
    Do not pre-fill components: even bounded LOCF before the rolling maximum
    would extend the original evidence by another window. Owner availability
    expires with its original score; observation receipts remain window events.
    """
    from ..io.ts_utils import fill_gaps, hours, slide

    required = list(SOFA2_COMPONENT_NAMES)
    observed_columns = [f"{name}_observed" for name in required]
    available_columns = [f"{name}_available" for name in required]
    aggregate_columns = [
        "sofa2",
        "sofa2_observed",
        "sofa2_available",
        "sofa2_n_observed_components",
        "sofa2_n_available_components",
        "sofa2_n_components",
    ]
    keep_components = ctx.kwargs.get("keep_components", False)
    source_time_marker = "_sofa2_source_assessment_time"

    # Component score and its two owner receipts have the same row keys.  Merge
    # all three columns per component in one indexed concat.  The previous
    # implementation first built the six-score wide frame, then independently
    # rebuilt a 12-receipt wide frame, and finally outer-joined both.  At eICU
    # scale those simultaneously live frames were a primary peak-memory owner.
    sidecars: dict[str, list[str]] = {}
    issued_observed_receipts: set[str] = set()
    issued_available_receipts: set[str] = set()
    for name, table in tables.items():
        if name not in required:
            continue
        for suffix in ("observed", "available"):
            receipt_name = f"{name}_{suffix}"
            if receipt_name not in table.data:
                continue
            if suffix == "observed":
                issued_observed_receipts.add(receipt_name)
            else:
                issued_available_receipts.add(receipt_name)
            sidecars.setdefault(name, []).append(receipt_name)

    data, id_columns, index_column = _merge_tables(
        tables,
        ctx=ctx,
        how="outer",
        sidecar_columns=sidecars,
    )

    if data.empty:
        cols = id_columns + ([index_column] if index_column else [])
        if keep_components:
            cols += required + observed_columns + available_columns
        cols += aggregate_columns
        return _as_icutbl(
            pd.DataFrame(columns=cols).astype({
                name: "float64"
                for name in cols if name not in id_columns and name != index_column
            }),
            id_columns=id_columns,
            index_column=index_column,
            value_column="sofa2",
        )

    # Owner-issued receipts are authoritative. A legacy score-only input is an
    # explicit assertion by its caller and keeps the pre-receipt behavior.
    for name in required:
        if name not in data:
            data[name] = np.nan
        asserted = data[name].notna().astype(int)
        observed_name = f"{name}_observed"
        available_name = f"{name}_available"
        if observed_name not in issued_observed_receipts:
            data[observed_name] = asserted
        elif observed_name not in data:
            data[observed_name] = 0
        if available_name not in issued_available_receipts:
            data[available_name] = asserted
        elif available_name not in data:
            data[available_name] = 0

    # A component scorer can emit a missing-as-normal zero while its owner says
    # no valid state was available. Convert only those owner-attested synthetic
    # values to missing before LOCF. This preserves day-1 sum(skipna=True) == 0,
    # while allowing a prior valid state to carry across auxiliary-only events.
    for name in required:
        available_name = f"{name}_available"
        if available_name not in issued_available_receipts:
            continue
        owner_available = pd.to_numeric(
            data[available_name], errors="coerce"
        ).eq(1) & data[name].notna()
        data[name] = data[name].where(owner_available)
        data[available_name] = data[available_name].where(owner_available)

    win_length = ctx.kwargs.get("win_length", hours(24))
    worst_val_fun = ctx.kwargs.get("worst_val_fun", "max")
    full_window = ctx.kwargs.get("full_window", False)
    if worst_val_fun == "max":
        worst_val_fun = "max_or_na"
    elif worst_val_fun == "min":
        worst_val_fun = "min_or_na"
    if win_length is None:
        win_length = hours(24)
    elif hasattr(win_length, "total_seconds"):
        win_length = pd.Timedelta(win_length)

    _, sofa2_before = _score_grid_and_window(None, ctx, win_length)
    if index_column and index_column in data.columns:
        id_cols_to_group = list(id_columns) if id_columns else []
        sort_columns = id_cols_to_group + [index_column]
        data = data.sort_values(sort_columns)

        # Keep the distinction between a real component-owned assessment row
        # and an empty row introduced only by ``fill_gaps``.  The published
        # SOFA-2 primary policy normal-imputes a missing patient-level domain,
        # but it does not create a score observation at an hour where no owner
        # supplied any row.  Encoding the source time itself lets the rolling
        # bulk path preserve that distinction with a built-in ``max`` instead
        # of falling back to the slow per-stay Python implementation.
        if pd.api.types.is_numeric_dtype(data[index_column]):
            data[source_time_marker] = pd.to_numeric(
                data[index_column], errors="coerce"
            )
        else:
            source_time = pd.to_datetime(data[index_column], errors="coerce")
            data[source_time_marker] = source_time.astype("int64") / 1_000_000_000

        if id_cols_to_group and len(data) > 1:
            diffs = (
                data.groupby(id_cols_to_group, sort=False)[index_column]
                .diff()
                .dropna()
            )
            if pd.api.types.is_numeric_dtype(diffs):
                positive_diffs = diffs[diffs > 0]
            else:
                positive_diffs = diffs[diffs > pd.Timedelta(0)]
            if len(positive_diffs) > 0:
                interval, sofa2_before = _score_grid_and_window(None, ctx, win_length)
                data = fill_gaps(
                    data,
                    id_cols=id_cols_to_group,
                    index_col=index_column,
                    interval=interval,
                    limits=_compose_fill_limits(
                        data,
                        id_cols_to_group,
                        index_column,
                        ctx,
                    ),
                    method="none",
                    # The grid keeps float64: it also carries the source
                    # assessment time, which float32 would round (lead-r13
                    # final review A7).
                )

        # The rolling window alone bounds score and availability carry, as in
        # SOFA-1. Filling first would keep stale evidence past win_length.
        data[observed_columns] = data[observed_columns].fillna(0)

        agg_dict = {name: worst_val_fun for name in required}
        agg_dict.update(
            {
                name: "max_or_na"
                for name in observed_columns + available_columns
            }
        )
        agg_dict[source_time_marker] = "max_or_na"
        data = slide(
            data,
            list(id_columns),
            index_column,
            before=sofa2_before,
            after=pd.Timedelta(0),
            agg_func=agg_dict,
            full_window=full_window,
            _pre_sorted=True,
        )

    data["sofa2_n_observed_components"] = (
        data[observed_columns].fillna(0).sum(axis=1).astype(int)
    )
    data["sofa2_n_available_components"] = (
        data[available_columns].fillna(0).sum(axis=1).astype(int)
    )
    data["sofa2_n_components"] = data["sofa2_n_available_components"]
    available_frame = data[available_columns].fillna(0).eq(1)
    all_available = available_frame.all(axis=1)
    all_observed = data[observed_columns].fillna(0).eq(1).all(axis=1)
    component_valid = data[required].notna().all(axis=1)
    # SOFA-2's primary published missing-data policy assigns an unavailable
    # patient-level domain its normal value (zero).  Owner receipts remain
    # authoritative for the complete-case sensitivity flag: a non-zero value
    # with a false receipt is ignored here rather than allowed to inflate the
    # score.  A database lacking an entire organ-domain owner still fails
    # closed and publishes no total.
    effective_components = data[required].where(
        available_frame.to_numpy(),
        0,
    )
    primary_total = (
        effective_components.fillna(0).sum(axis=1).round().astype("Int64")
    )
    component_support = (
        data[required].notna().any(axis=1)
        | available_frame.any(axis=1)
        | data[observed_columns].fillna(0).eq(1).any(axis=1)
    )
    if source_time_marker in data:
        if pd.api.types.is_numeric_dtype(data[index_column]):
            current_time = pd.to_numeric(data[index_column], errors="coerce")
            source_row = np.isclose(
                pd.to_numeric(data[source_time_marker], errors="coerce"),
                current_time,
                rtol=0.0,
                atol=0.01,
                equal_nan=False,
            )
        else:
            current_time = (
                pd.to_datetime(data[index_column], errors="coerce").astype("int64")
                / 1_000_000_000
            )
            source_row = np.isclose(
                pd.to_numeric(data[source_time_marker], errors="coerce"),
                current_time,
                rtol=0.0,
                atol=256.0,
                equal_nan=False,
            )
        scoring_domain = component_support | source_row
    else:
        scoring_domain = pd.Series(True, index=data.index)
    data["sofa2"] = primary_total.where(scoring_domain)
    database = getattr(getattr(ctx.data_source, "config", None), "name", "")
    structural_support = sofa2_total_structurally_supported(database)
    if not structural_support:
        data["sofa2"] = pd.Series(pd.NA, index=data.index, dtype="Int64")
    complete = all_available & component_valid & structural_support
    data["sofa2_available"] = complete.astype("int8")
    data["sofa2_observed"] = (complete & all_observed).astype("int8")

    cols = id_columns + ([index_column] if index_column else [])
    if keep_components:
        cols += required + observed_columns + available_columns
    cols += aggregate_columns
    frame = data[[col for col in cols if col in data.columns]]
    return _as_icutbl(
        frame.reset_index(drop=True),
        id_columns=id_columns,
        index_column=index_column,
        value_column="sofa2",
    )

def _callback_mews(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate MEWS score with 24-hour LOCF as in R ricu."""
    data, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + ["mews"]
        return _as_icutbl(pd.DataFrame(columns=cols).astype({"mews": "float64"}), id_columns=id_columns, index_column=index_column, value_column="mews")

    # Apply 24-hour LOCF to input columns (matching R ricu slide + locf)
    # R ricu: cnc <- c("hr", "avpu", "temp", "sbp", "resp")
    #         slide(res, lapply(.SD, locf), before = win_length, .SDcols = cnc)
    value_cols = ["hr", "avpu", "temp", "sbp", "resp"]
    data = _apply_locf_24h(data, id_columns, index_column, value_cols, win_length_hours=24.0)

    # Handle avpu NaN: R ricu fifelse(x == "A", 0L, 3L) returns NA for NA input,
    # and rowSums(.SD, na.rm=TRUE) treats NA as 0. So we preprocess NaN -> "A".
    avpu_col = data.get("avpu")
    if avpu_col is not None:
        avpu_col = avpu_col.astype(str)
        # Treat NaN (converted to "nan") and empty as "A" (score 0)
        avpu_col = avpu_col.replace({"nan": "A", "None": "A", "": "A", "<NA>": "A"})
    else:
        avpu_col = pd.Series("A", index=data.index)

    result = mews_score(
        sbp=pd.to_numeric(data.get("sbp")),
        hr=pd.to_numeric(data.get("hr")),
        resp=pd.to_numeric(data.get("resp")),
        temp=pd.to_numeric(data.get("temp")),
        avpu=avpu_col,
    )
    data["mews"] = result
    cols = id_columns + ([index_column] if index_column else []) + ["mews"]
    return _as_icutbl(data[cols].reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column="mews")

def _callback_news(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate NEWS score with 24-hour LOCF as in R ricu."""
    data, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + ["news"]
        return _as_icutbl(pd.DataFrame(columns=cols).astype({"news": "float64"}), id_columns=id_columns, index_column=index_column, value_column="news")

    # R ricu: res <- res[is.na(get("supp_o2")), c("supp_o2") := FALSE]
    # Fill NA supp_o2 with FALSE BEFORE LOCF (so TRUE values propagate, but NA → FALSE stays FALSE)
    if "supp_o2" in data.columns:
        data["supp_o2"] = data["supp_o2"].fillna(False)

    # Apply 24-hour LOCF to input columns (matching R ricu slide + locf)
    # R ricu: cnc <- c("hr", "avpu", "supp_o2", "o2sat", "temp", "sbp", "resp")
    #         slide(res, lapply(.SD, locf), before = win_length, .SDcols = cnc)
    value_cols = ["hr", "avpu", "supp_o2", "o2sat", "temp", "sbp", "resp"]
    data = _apply_locf_24h(data, id_columns, index_column, value_cols, win_length_hours=24.0)

    # Handle avpu NaN: R ricu fifelse(x == "A", 0L, 3L) returns NA for NA input,
    # and rowSums(.SD, na.rm=TRUE) treats NA as 0. So we preprocess NaN -> "A".
    avpu_col = data.get("avpu")
    if avpu_col is not None:
        avpu_col = avpu_col.astype(str)
        # Treat NaN (converted to "nan") and empty as "A" (score 0)
        avpu_col = avpu_col.replace({"nan": "A", "None": "A", "": "A", "<NA>": "A"})
    else:
        avpu_col = pd.Series("A", index=data.index)

    # supp_o2 should already be filled with False for NA values (done before LOCF)
    supp_o2_col = data.get("supp_o2")
    if supp_o2_col is not None:
        supp_o2_col = supp_o2_col.astype(bool)
    else:
        supp_o2_col = pd.Series(False, index=data.index)

    result = news_score(
        resp=pd.to_numeric(data.get("resp")),
        o2sat=pd.to_numeric(data.get("o2sat")),
        temp=pd.to_numeric(data.get("temp")),
        sbp=pd.to_numeric(data.get("sbp")),
        hr=pd.to_numeric(data.get("hr")),
        supp_o2=supp_o2_col,
        avpu=avpu_col,
        keep_components=False,
    )
    data["news"] = result
    cols = id_columns + ([index_column] if index_column else []) + ["news"]
    return _as_icutbl(data[cols].reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column="news")


def _apply_locf_window(
    data: pd.DataFrame,
    id_columns: List[str],
    index_column: Optional[str],
    value_columns: List[str],
    window_hours: float = 6.0,
) -> pd.DataFrame:
    """
    Apply Last Observation Carried Forward (LOCF) within a sliding window.
    
    This is an alias for _apply_locf_24h with a configurable window size.
    Used by GCS callback with default 6-hour window.
    """
    return _apply_locf_24h(
        data=data,
        id_columns=id_columns,
        index_column=index_column,
        value_columns=value_columns,
        win_length_hours=window_hours,
    )


def _apply_locf_24h(
    data: pd.DataFrame,
    id_columns: List[str],
    index_column: Optional[str],
    value_columns: List[str],
    win_length_hours: float = 24.0,
) -> pd.DataFrame:
    """
    Apply Last Observation Carried Forward (LOCF) within a 24-hour sliding window.
    
    This replicates the R ricu behavior:
    - slide(res, !!exp, before = win_length, .SDcols = cnc)
    - where exp = substitute(lapply(.SD, fun), list(fun = locf))
    
    For each time point, look backward within the window at ORIGINAL observations
    (not LOCF-filled values) and take the last non-NA value. This prevents
    cascading propagation beyond the original window.
    
    Args:
        data: DataFrame with measurements
        id_columns: List of ID columns for grouping (e.g., ['stay_id'])
        index_column: Time column name (e.g., 'charttime')
        value_columns: List of columns to apply LOCF on
        win_length_hours: Window length in hours (default 24)
        
    Returns:
        DataFrame with LOCF applied to specified columns
    """
    if data.empty or not index_column or not value_columns:
        return data
    
    # Ensure data is sorted by id and time
    sort_cols = id_columns + [index_column]
    data = data.sort_values(sort_cols).reset_index(drop=True)
    
    # Convert index_column to numeric (hours) if it's not already
    time_col = data[index_column]
    if pd.api.types.is_timedelta64_dtype(time_col):
        time_hours = time_col.dt.total_seconds() / 3600
    elif pd.api.types.is_numeric_dtype(time_col):
        time_hours = time_col  # Assume already in hours
    else:
        try:
            time_hours = pd.to_timedelta(time_col).dt.total_seconds() / 3600
        except Exception:
            # If cannot convert, use simple forward fill without time limit
            for col in value_columns:
                if col in data.columns:
                    data[col] = data.groupby(id_columns, dropna=False)[col].ffill()
            return data
    
    data["_time_hours_"] = time_hours
    
    # ⚡ Fully vectorized LOCF — no groupby.apply(), no per-patient Python dispatch.
    # Uses pandas ffill + time window mask to achieve O(n) total complexity.
    for col in value_columns:
        if col not in data.columns:
            continue
        
        # Save original non-NA positions and values
        valid_mask = data[col].notna()
        
        # Record the time of each valid observation
        data["_last_valid_time_"] = np.where(valid_mask, data["_time_hours_"], np.nan)
        
        # Forward-fill the last-valid-time within each patient group
        data["_last_valid_time_"] = data.groupby(id_columns, dropna=False, sort=False)["_last_valid_time_"].ffill()
        
        # Forward-fill the value within each patient group
        data[col] = data.groupby(id_columns, dropna=False, sort=False)[col].ffill()
        
        # Mask values that are outside the time window
        outside_window = (data["_time_hours_"] - data["_last_valid_time_"]) > win_length_hours
        data[col] = data[col].mask(outside_window)
    
    data = data.drop(columns=["_time_hours_", "_last_valid_time_"], errors="ignore")
    
    return data


def _callback_qsofa(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate qSOFA score with 24-hour LOCF as in R ricu."""
    data, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + ["qsofa"]
        return _as_icutbl(pd.DataFrame(columns=cols).astype({"qsofa": "float64"}), id_columns=id_columns, index_column=index_column, value_column="qsofa")

    # Apply 24-hour LOCF to input columns (matching R ricu slide + locf)
    value_cols = ["sbp", "resp", "gcs"]
    data = _apply_locf_24h(data, id_columns, index_column, value_cols, win_length_hours=24.0)

    data["qsofa"] = qsofa_score(
        sbp=pd.to_numeric(data.get("sbp")),
        resp=pd.to_numeric(data.get("resp")),
        gcs=pd.to_numeric(data.get("gcs")),
    )
    cols = id_columns + ([index_column] if index_column else []) + ["qsofa"]
    return _as_icutbl(data[cols].reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column="qsofa")

def _callback_sirs(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate SIRS score with 24-hour LOCF as in R ricu."""
    data, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + ["sirs"]
        return _as_icutbl(pd.DataFrame(columns=cols).astype({"sirs": "float64"}), id_columns=id_columns, index_column=index_column, value_column="sirs")

    # Apply 24-hour LOCF to input columns (matching R ricu slide + locf)
    value_cols = ["temp", "hr", "resp", "wbc", "pco2", "bnd"]
    data = _apply_locf_24h(data, id_columns, index_column, value_cols, win_length_hours=24.0)

    index = data.index
    data["sirs"] = sirs_score(
        temp=_get_numeric_series(data, "temp", index=index),
        hr=_get_numeric_series(data, "hr", index=index),
        resp=_get_numeric_series(data, "resp", index=index),
        pco2=_get_numeric_series(data, "pco2", index=index),
        wbc=_get_numeric_series(data, "wbc", index=index),
        bnd=_get_numeric_series(data, "bnd", index=index),
    )
    cols = id_columns + ([index_column] if index_column else []) + ["sirs"]
    return _as_icutbl(data[cols].reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column="sirs")


def _match_fio2_fallback_loop(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    id_columns: list,
    index_column: str,
    left_col: str,
    right_col: str,
    match_win: pd.Timedelta,
    direction: str = 'forward'
) -> pd.DataFrame:
    """
    Fallback loop for merge_asof when the by parameter fails.
    
    🚀 OPTIMIZATION 2025-01-31: Instead of looping through each patient,
    we add a large offset to each patient's time values to make the global
    time column monotonically increasing. This allows using merge_asof's
    optimized C implementation for the entire dataset at once.
    """
    if left_df.empty or right_df.empty:
        return pd.DataFrame(columns=id_columns + [index_column, left_col, right_col])
    
    # 按 key + time 排序
    left_sorted = left_df.sort_values(by=id_columns + [index_column]).reset_index(drop=True)
    right_sorted = right_df.sort_values(by=id_columns + [index_column]).reset_index(drop=True)
    
    # 🔧 Align ID column dtypes (int32 vs int64 from different DuckDB sources)
    for col in id_columns:
        if col in left_sorted.columns and col in right_sorted.columns:
            if left_sorted[col].dtype != right_sorted[col].dtype:
                common_dtype = np.result_type(left_sorted[col].dtype, right_sorted[col].dtype)
                left_sorted[col] = left_sorted[col].astype(common_dtype)
                right_sorted[col] = right_sorted[col].astype(common_dtype)

    # 创建 key 到整数索引的映射（用于计算偏移量）
    all_keys = pd.concat([left_sorted[id_columns[0]], right_sorted[id_columns[0]]]).unique()
    key_to_idx = {k: i for i, k in enumerate(sorted(all_keys))}
    
    # 计算足够大的偏移量：比最大时间范围大很多
    time_range_left = left_sorted[index_column].max() - left_sorted[index_column].min()
    time_range_right = right_sorted[index_column].max() - right_sorted[index_column].min()
    
    # 处理 Timedelta 和数值类型
    def to_numeric(val):
        if isinstance(val, pd.Timedelta):
            return val.total_seconds() / 3600.0  # 转换为小时
        return val
    
    time_range = max(to_numeric(time_range_left), to_numeric(time_range_right))
    if pd.isna(time_range) or time_range <= 0:
        time_range = 1000000.0
    large_offset = time_range * 10  # 10倍时间范围作为偏移
    
    # 添加全局单调时间列
    left_sorted = left_sorted.copy()
    right_sorted = right_sorted.copy()
    
    # 检测时间列类型并转换为数值（小时）
    is_timedelta = pd.api.types.is_timedelta64_dtype(left_sorted[index_column])
    is_datetime = pd.api.types.is_datetime64_any_dtype(left_sorted[index_column])
    
    if is_timedelta:
        left_sorted['_time_numeric'] = left_sorted[index_column].dt.total_seconds() / 3600.0
        right_sorted['_time_numeric'] = right_sorted[index_column].dt.total_seconds() / 3600.0
        time_col_for_merge = '_time_numeric'
    elif is_datetime:
        # 转换为从最小时间开始的小时数
        min_time = min(left_sorted[index_column].min(), right_sorted[index_column].min())
        left_sorted['_time_numeric'] = (left_sorted[index_column] - min_time).dt.total_seconds() / 3600.0
        right_sorted['_time_numeric'] = (right_sorted[index_column] - min_time).dt.total_seconds() / 3600.0
        time_col_for_merge = '_time_numeric'
    else:
        # 已经是数值类型
        time_col_for_merge = index_column
    
    left_sorted['_time_global'] = (
        left_sorted[time_col_for_merge] + 
        left_sorted[id_columns[0]].map(key_to_idx) * large_offset
    )
    right_sorted['_time_global'] = (
        right_sorted[time_col_for_merge] + 
        right_sorted[id_columns[0]].map(key_to_idx) * large_offset
    )
    
    # tolerance 已经是小时单位（因为 _time_global 是小时）
    effective_tolerance = match_win
    if isinstance(match_win, pd.Timedelta):
        effective_tolerance = match_win.total_seconds() / 3600.0
    
    try:
        # 批量 merge_asof - 使用 _time_global 作为 on 列，by 列保持原样
        merged = pd.merge_asof(
            left_sorted[[*id_columns, '_time_global', left_col]],
            right_sorted[[*id_columns, '_time_global', right_col]],
            on='_time_global',
            by=id_columns,
            tolerance=effective_tolerance,
            direction='backward'
        )
        
        # 恢复原始时间列
        time_numeric_restored = merged['_time_global'] - merged[id_columns[0]].map(key_to_idx) * large_offset
        
        if is_timedelta:
            # 从数值（小时）转换回 Timedelta
            merged[index_column] = pd.to_timedelta(time_numeric_restored, unit='h')
        elif is_datetime:
            # 从数值（小时）转换回 datetime
            merged[index_column] = min_time + pd.to_timedelta(time_numeric_restored, unit='h')
        else:
            # 数值类型直接使用
            merged[index_column] = time_numeric_restored
        
        # 删除临时列
        merged = merged.drop(columns=['_time_global'])
        
        return merged[id_columns + [index_column, left_col, right_col]]
        
    except Exception as e:
        # 如果批量方法失败，回退到原始的逐个循环方法
        logger.debug(f"Batch merge_asof failed: {e}, falling back to per-patient loop")
        return _match_fio2_fallback_loop_original(
            left_df, right_df, id_columns, index_column,
            left_col, right_col, match_win, direction
        )


def _match_fio2_fallback_loop_original(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    id_columns: list,
    index_column: str,
    left_col: str,
    right_col: str,
    match_win: pd.Timedelta,
    direction: str = 'forward'
) -> pd.DataFrame:
    """
    Original fallback loop - processes each patient individually.
    Used when the optimized batch method fails.
    """
    result_list = []
    
    # 转换 tolerance 为数值类型（如果时间列是数值）
    effective_tolerance = match_win
    if pd.api.types.is_numeric_dtype(left_df[index_column]):
        if isinstance(match_win, pd.Timedelta):
            effective_tolerance = match_win.total_seconds() / 3600.0
    
    unique_ids = left_df[id_columns[0]].unique()
    failed_ids = []
    for id_val in unique_ids:
        left_mask = left_df[id_columns[0]] == id_val
        right_mask = right_df[id_columns[0]] == id_val
        
        left_group = left_df[left_mask].sort_values(by=index_column).reset_index(drop=True)
        right_group = right_df[right_mask]
        
        if len(right_group) == 0:
            continue
            
        right_group = right_group.sort_values(by=index_column).reset_index(drop=True)
        
        try:
            merged = pd.merge_asof(
                left_group[[index_column, left_col]],
                right_group[[index_column, right_col]],
                on=index_column,
                tolerance=effective_tolerance,
                direction='backward'
            )
            for col in id_columns:
                merged[col] = id_val
            result_list.append(merged)
        except Exception as exc:
            failed_ids.append((id_val, str(exc)))
            continue

    if failed_ids:
        logger.warning(
            "merge_asof fallback skipped %d/%d patient groups for %s/%s; "
            "first failures=%s",
            len(failed_ids),
            len(unique_ids),
            left_col,
            right_col,
            failed_ids[:5],
        )
    
    if result_list:
        return pd.concat(result_list, ignore_index=True)
    else:
        return pd.DataFrame(columns=id_columns + [index_column, left_col, right_col])


def _match_fio2(
    tables: Dict[str, ICUTable],
    o2_col: str,  # po2 or o2sat
    fio2_col: str,  # fio2
    match_win: pd.Timedelta,
    mode: str = "match_vals",
    fix_na_fio2: bool = False,
    ctx: Optional[ConceptCallbackContext] = None,  # Use ConceptCallbackContext
    database: str = None,  # 数据库名称，用于FiO2单位转换
) -> tuple[pd.DataFrame, list[str], Optional[str]]:
    """
    Match FiO2 with PO2/O2Sat measurements within a time window.
    
    This replicates R ricu's match_fio2() function:
    - mode="match_vals": Rolling join within match_win
    - mode="extreme_vals": Merge + sliding window with min(o2) and max(fio2)
    - mode="fill_gaps": Fill gaps + sliding window
    
    Args:
        tables: Dict with o2_col and fio2_col tables
        o2_col: Name of oxygen measurement (po2 or o2sat)
        fio2_col: Name of FiO2 measurement
        match_win: Time window for matching
        mode: Matching mode
        fix_na_fio2: Explicit opt-in to assume 21% room air when FiO2 is missing
        ctx: ConceptCallbackContext for automatic ID conversion
        
    Returns:
        Merged DataFrame, id_columns, index_column
    """
    from ..io.ts_utils import slide, fill_gaps
    
    o2_tbl = tables[o2_col]
    fio2_tbl = tables[fio2_col]
    
    # 🔧 FIX 2025-01-31: 提前检查空数据并返回空结果
    o2_empty = (not hasattr(o2_tbl, 'data') or o2_tbl.data is None or len(o2_tbl.data) == 0)
    
    if o2_empty:
        # A ratio cannot be calculated without its numerator.  Return an empty
        # table with a stable schema before the as-of join; otherwise a
        # database with FiO2 but no O2 observations raises KeyError because the
        # empty numerator frame has no physical time column.
        default_id_col = 'stay_id'  # 通用默认值
        default_idx_col = 'charttime'
        metadata_source = o2_tbl if isinstance(o2_tbl, ICUTable) else fio2_tbl
        if isinstance(metadata_source, ICUTable):
            if metadata_source.id_columns:
                default_id_col = metadata_source.id_columns[0]
            if metadata_source.index_column:
                default_idx_col = metadata_source.index_column
        if ctx is not None and hasattr(ctx, 'data_source') and ctx.data_source is not None:
            cfg = ctx.data_source.config
            # 优先使用 icustay 的 ID（如 AUMC 的 admissionid）
            if hasattr(cfg, 'id_configs') and 'icustay' in cfg.id_configs:
                default_id_col = cfg.id_configs['icustay'].id
            elif hasattr(cfg, 'stay_id'):
                default_id_col = cfg.stay_id
            if hasattr(cfg, 'index_column'):
                default_idx_col = cfg.index_column
        empty_df = pd.DataFrame(
            columns=[default_id_col, default_idx_col, o2_col, fio2_col]
        )
        return empty_df, [default_id_col], default_idx_col
    
    # Try automatic ID conversion if IDs don't match and ctx is available
    if ctx is not None:
        id_columns, index_column, converted_tables = _assert_shared_schema(
            {o2_col: o2_tbl, fio2_col: fio2_tbl},
            ctx=ctx,
            convert_ids=True
        )
        
        # Use converted tables if conversion happened
        if converted_tables:
            o2_tbl = converted_tables[o2_col]
            fio2_tbl = converted_tables[fio2_col]
    else:
        # No context available, just check schema without conversion
        id_columns, index_column, _ = _assert_shared_schema(
            {o2_col: o2_tbl, fio2_col: fio2_tbl},
            ctx=None,
            convert_ids=False
        )
    
    if mode == "match_vals":
        # Rolling join: merge o2 and fio2 within time window
        # 🚀 Optimized: avoid full-table copies, skip datetime conversion for numeric time,
        # use single merge_asof (matching R ricu's single rolling join)

        # Detect time columns and value columns
        o2_idx_col = o2_tbl.index_column
        fio2_idx_col = fio2_tbl.index_column
        o2_val_col = o2_tbl.value_column or o2_col
        fio2_val_col = fio2_tbl.value_column or fio2_col

        time_col_priority = ['charttime', 'measuredat_minutes', 'datetime', 'givenat', 'measuredat']

        def _detect_time_col(df, declared):
            if declared and declared in df.columns and not df[declared].isna().all():
                return declared
            for col in time_col_priority:
                if col in df.columns and not df[col].isna().all():
                    return col
            return declared

        o2_actual_time = _detect_time_col(o2_tbl.data, o2_idx_col)
        fio2_actual_time = _detect_time_col(fio2_tbl.data, fio2_idx_col)
        unified_time_col = 'charttime'
        index_column = unified_time_col

        # 🚀 Select only needed columns first, THEN copy (avoid copying wide tables)
        o2_cols_needed = list(set(id_columns + [o2_actual_time, o2_val_col]))
        fio2_cols_needed = list(set(id_columns + [fio2_actual_time, fio2_val_col]))
        o2_subset = o2_tbl.data[[c for c in o2_cols_needed if c in o2_tbl.data.columns]].copy()
        fio2_subset = fio2_tbl.data[[c for c in fio2_cols_needed if c in fio2_tbl.data.columns]].copy()

        # Rename to unified column names
        if o2_actual_time != unified_time_col and o2_actual_time in o2_subset.columns:
            o2_subset.rename(columns={o2_actual_time: unified_time_col}, inplace=True)
        if fio2_actual_time != unified_time_col and fio2_actual_time in fio2_subset.columns:
            fio2_subset.rename(columns={fio2_actual_time: unified_time_col}, inplace=True)
        if o2_val_col != o2_col and o2_val_col in o2_subset.columns:
            o2_subset.rename(columns={o2_val_col: o2_col}, inplace=True)
        if fio2_val_col != fio2_col and fio2_val_col in fio2_subset.columns:
            fio2_subset.rename(columns={fio2_val_col: fio2_col}, inplace=True)

        # FiO2 unit standardization
        if database is not None and not fio2_subset.empty and fio2_col in fio2_subset.columns:
            fio2_subset = _standardize_fio2_units(
                fio2_subset, fio2_col, database,
                fio2_unit=((getattr(ctx, "kwargs", None) or {}).get("fio2_unit") if ctx is not None else None),
            )

        # dropna + sort
        o2_subset = o2_subset.dropna(subset=[unified_time_col]) if not o2_subset.empty else o2_subset
        fio2_subset = fio2_subset.dropna(subset=[unified_time_col]) if not fio2_subset.empty else fio2_subset

        if o2_subset.empty:
            return pd.DataFrame(columns=id_columns + [index_column]), id_columns, index_column

        if fio2_subset.empty:
            merged = o2_subset.copy()
            merged[fio2_col] = float('nan')
            merged["fio2_observed"] = False
            merged["fio2_imputed"] = False
            merged["fio2_assessment_reason"] = "missing_fio2"
            if fix_na_fio2:
                merged[fio2_col] = 21.0
                merged["fio2_imputed"] = True
                merged["fio2_assessment_reason"] = "room_air_assumption"
            return merged, id_columns, index_column

        # 🚀 Determine tolerance: use numeric tolerance for numeric time columns
        o2_time_is_numeric = pd.api.types.is_numeric_dtype(o2_subset[unified_time_col])
        fio2_time_is_numeric = pd.api.types.is_numeric_dtype(fio2_subset[unified_time_col])

        if o2_time_is_numeric and fio2_time_is_numeric:
            # Time is in hours — use numeric tolerance directly (skip datetime conversion)
            effective_tolerance = match_win.total_seconds() / 3600.0
        else:
            # Time is datetime — convert numeric side if mixed
            base_time = pd.Timestamp('2000-01-01')
            if o2_time_is_numeric:
                o2_subset[unified_time_col] = base_time + pd.to_timedelta(o2_subset[unified_time_col], unit='h')
            else:
                o2_subset[unified_time_col] = pd.to_datetime(o2_subset[unified_time_col], errors='coerce')
            if fio2_time_is_numeric:
                fio2_subset[unified_time_col] = base_time + pd.to_timedelta(fio2_subset[unified_time_col], unit='h')
            else:
                fio2_subset[unified_time_col] = pd.to_datetime(fio2_subset[unified_time_col], errors='coerce')
            effective_tolerance = match_win

        sort_cols = id_columns + [unified_time_col]
        # 🔧 Align by-column dtypes before merge_asof (int32 vs int64 from different DuckDB sources)
        for col in id_columns:
            if col in o2_subset.columns and col in fio2_subset.columns:
                if o2_subset[col].dtype != fio2_subset[col].dtype:
                    common_dtype = np.result_type(o2_subset[col].dtype, fio2_subset[col].dtype)
                    o2_subset[col] = o2_subset[col].astype(common_dtype)
                    fio2_subset[col] = fio2_subset[col].astype(common_dtype)

        o2_subset = o2_subset.sort_values(by=sort_cols, kind='mergesort').reset_index(drop=True)
        fio2_subset = fio2_subset.sort_values(by=sort_cols, kind='mergesort').reset_index(drop=True)

        # 🚀 Single backward merge_asof with per-patient time offset
        # R ricu: merge(o2, fio2, roll = match_win) = single backward rolling join.
        # Per-patient offset avoids 'by' parameter (which fails on dtype mismatches)
        # and cross-patient isolation is guaranteed by offset >> tolerance.
        id_col_name = id_columns[0] if id_columns else None

        if id_col_name is not None:
            # Compute numeric hours for offset computation
            if pd.api.types.is_numeric_dtype(o2_subset[unified_time_col]):
                o2_t = o2_subset[unified_time_col].values.astype(np.float64)
                fio2_t = fio2_subset[unified_time_col].values.astype(np.float64)
            else:
                _base = pd.Timestamp('2000-01-01')
                o2_t = (o2_subset[unified_time_col] - _base).dt.total_seconds().values / 3600.0
                fio2_t = (fio2_subset[unified_time_col] - _base).dt.total_seconds().values / 3600.0
            tol_hours = match_win.total_seconds() / 3600.0

            # Build per-patient offset (data already sorted by pid+time → global time is sorted)
            all_pids = np.union1d(o2_subset[id_col_name].unique(), fio2_subset[id_col_name].unique())
            pid_rank = dict(zip(sorted(all_pids), range(len(all_pids))))
            o2_prank = o2_subset[id_col_name].map(pid_rank).values
            fio2_prank = fio2_subset[id_col_name].map(pid_rank).values
            tr = max(np.ptp(o2_t[np.isfinite(o2_t)]) if np.isfinite(o2_t).any() else 0,
                     np.ptp(fio2_t[np.isfinite(fio2_t)]) if np.isfinite(fio2_t).any() else 0)
            offset = max(tr, 1000000.0) * 10 + 100

            o2_g = o2_t + o2_prank * offset
            fio2_g = fio2_t + fio2_prank * offset

            # Bidirectional merge_asof on global time (no 'by' parameter, no failure)
            # Both use direction='backward': perspective 1 finds fio2 before o2,
            # perspective 2 finds o2 before fio2. Together they cover all temporal orderings.
            left_o = pd.DataFrame({'_g': o2_g, o2_col: o2_subset[o2_col].values})
            right_f = pd.DataFrame({'_g': fio2_g, fio2_col: fio2_subset[fio2_col].values})
            result_fwd = pd.merge_asof(left_o, right_f, on='_g', tolerance=tol_hours, direction='backward')
            left_f = pd.DataFrame({'_g': fio2_g, fio2_col: fio2_subset[fio2_col].values})
            right_o = pd.DataFrame({'_g': o2_g, o2_col: o2_subset[o2_col].values})
            result_bwd = pd.merge_asof(left_f, right_o, on='_g', tolerance=tol_hours, direction='backward')

            merged = pd.concat([
                pd.DataFrame({
                    id_col_name: o2_subset[id_col_name].values,
                    unified_time_col: o2_subset[unified_time_col].values,
                    o2_col: result_fwd[o2_col].values,
                    fio2_col: result_fwd[fio2_col].values,
                }),
                pd.DataFrame({
                    id_col_name: fio2_subset[id_col_name].values,
                    unified_time_col: fio2_subset[unified_time_col].values,
                    o2_col: result_bwd[o2_col].values,
                    fio2_col: result_bwd[fio2_col].values,
                }),
            ], ignore_index=True)
        else:
            o2_sorted = o2_subset[[unified_time_col, o2_col]].sort_values(unified_time_col)
            fio2_sorted = fio2_subset[[unified_time_col, fio2_col]].sort_values(unified_time_col)
            fwd = pd.merge_asof(o2_sorted, fio2_sorted, on=unified_time_col, tolerance=effective_tolerance, direction='backward')
            bwd = pd.merge_asof(fio2_sorted, o2_sorted, on=unified_time_col, tolerance=effective_tolerance, direction='backward')
            merged = pd.concat([fwd, bwd], ignore_index=True)

        # Convert datetime back to numeric if we converted above
        if not (o2_time_is_numeric and fio2_time_is_numeric) and (o2_time_is_numeric or fio2_time_is_numeric):
            try:
                merged[unified_time_col] = (
                    pd.to_datetime(merged[unified_time_col], errors='coerce') - base_time
                ) / pd.Timedelta(hours=1)
            except Exception:
                logger.debug(
                    "Failed to restore merged FiO2 time column %s",
                    unified_time_col,
                    exc_info=True,
                )
            
    else:
        # mode = "extreme_vals" or "fill_gaps"
        # Merge all data
        merged, id_columns, index_column = _merge_tables({o2_col: o2_tbl, fio2_col: fio2_tbl}, ctx=ctx, how='outer')
        
        if mode == "fill_gaps" and index_column:
            # Fill gaps in time series
            from ..io.ts_utils import fill_gaps
            merged = fill_gaps(
                merged, 
                id_columns, 
                index_column, 
                pd.Timedelta(hours=1),  # Use hourly interval
                method='none'
            )
        
        # Apply sliding window: min(o2) and max(fio2)
        if index_column and not merged.empty:
            from ..io.ts_utils import slide
            from ..utils import min_or_na, max_or_na
            
            agg_dict = {}
            if o2_col in merged.columns:
                agg_dict[o2_col] = min_or_na
            if fio2_col in merged.columns:
                agg_dict[fio2_col] = max_or_na
            
            if agg_dict:
                merged = slide(
                    merged,
                    id_columns,
                    index_column,
                    before=match_win,
                    after=pd.Timedelta(0),
                    agg_func=agg_dict,
                    full_window=False
                )
    
    # The bidirectional as-of match can produce the same physiological pair
    # twice when O2 and FiO2 share an exact timestamp. A ratio concept is one
    # observation per unique matched pair, not one row per join direction.
    dedup_columns = [
        column
        for column in [*id_columns, index_column, o2_col, fio2_col]
        if column and column in merged.columns
    ]
    if dedup_columns:
        merged = merged.drop_duplicates(subset=dedup_columns).reset_index(drop=True)

    if fio2_col in merged.columns:
        missing_fio2 = merged[fio2_col].isna()
        merged["fio2_observed"] = ~missing_fio2
        merged["fio2_imputed"] = False
        merged["fio2_assessment_reason"] = np.where(
            missing_fio2,
            "missing_fio2",
            "observed",
        )
        if fix_na_fio2:
            merged.loc[missing_fio2, fio2_col] = 21.0
            merged.loc[missing_fio2, "fio2_imputed"] = True
            merged.loc[
                missing_fio2,
                "fio2_assessment_reason",
            ] = "room_air_assumption"
    
    return merged, id_columns, index_column

def _callback_pafi(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
    *,
    source_col_a: str,  # po2 or o2sat
    source_col_b: str,  # fio2
    output_col: str,    # pafi or safi
    database: str = None,  # 数据库名称，用于FiO2单位转换
) -> ICUTable:
    """
    Calculate PaO2/FiO2 ratio (pafi) or SpO2/FiO2 ratio (safi).
    
    完整复刻 R ricu 的 pafi/safi 函数:
    - 支持3种匹配模式: match_vals, extreme_vals, fill_gaps
    - 在时间窗口内匹配 po2/o2sat 和 fio2
    - 默认保留缺失 FiO2；仅在显式选择时假定 21% 室内空气
    - 过滤无效值
    
    Args:
        tables: 概念表字典
        ctx: 回调上下文,可包含:
            - match_win: 匹配时间窗口 (默认: 2小时)
            - mode: 匹配模式 (默认: "match_vals")
            - fix_na_fio2: 显式填充缺失FiO2 (默认: False)
        source_col_a: po2 或 o2sat 列名
        source_col_b: fio2 列名
        output_col: 输出列名 (pafi 或 safi)
        
    Returns:
        包含计算结果的 ICUTable
        
    Examples:
        >>> # PaFi = 100 * PaO2 / FiO2
        >>> pafi_tbl = _callback_pafi(
        ...     {"po2": po2_tbl, "fio2": fio2_tbl},
        ...     ctx,
        ...     source_col_a="po2",
        ...     source_col_b="fio2", 
        ...     output_col="pafi"
        ... )
    """
    # Get parameters from context (with R ricu defaults)
    match_win = ctx.kwargs.get('match_win', pd.Timedelta(hours=2))
    mode = ctx.kwargs.get('mode', 'match_vals')
    fix_na_fio2 = ctx.kwargs.get('fix_na_fio2', False)
    
    # Validate mode
    if mode not in ['match_vals', 'extreme_vals', 'fill_gaps']:
        mode = 'match_vals'
    
    # Convert match_win to pd.Timedelta if needed
    if isinstance(match_win, (int, float)):
        match_win = pd.Timedelta(hours=match_win)
    elif hasattr(match_win, 'total_seconds'):  # datetime.timedelta
        match_win = pd.Timedelta(match_win)
    
    # Ensure tables don't have MultiIndex columns
    cleaned_tables = {}
    for name, table in tables.items():
        if isinstance(table, ICUTable):
            table_data = table.data.copy()
            # Reset MultiIndex index
            if isinstance(table_data.index, pd.MultiIndex):
                table_data = table_data.reset_index()
            # Flatten MultiIndex columns
            if isinstance(table_data.columns, pd.MultiIndex):
                new_cols = []
                for col in table_data.columns:
                    if isinstance(col, tuple):
                        # Join tuple elements, skipping empty strings
                        parts = [str(c) for c in col if c and str(c).strip()]
                        new_col = '_'.join(parts) if parts else name
                        new_cols.append(new_col)
                    else:
                        new_cols.append(str(col))
                table_data.columns = new_cols
            # Recreate ICUTable with cleaned data
            cleaned_tables[name] = ICUTable(
                data=table_data,
                id_columns=table.id_columns,
                index_column=table.index_column,
                value_column=table.value_column,
                unit_column=table.unit_column,
                time_columns=table.time_columns,
            )
        else:
            cleaned_tables[name] = table
    
    # Match FiO2 with O2 measurements
    data, id_columns, index_column = _match_fio2(
        cleaned_tables,
        source_col_a,
        source_col_b,
        match_win,
        mode,
        fix_na_fio2,
        ctx=ctx,  # Pass callback context directly
        database=database  # Pass database for FiO2 unit conversion
    )
    
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + [output_col]
        return _as_icutbl(pd.DataFrame(columns=cols), id_columns=id_columns, index_column=index_column, value_column=output_col)

    # Get series (already renamed in _match_fio2)
    o2 = pd.to_numeric(data.get(source_col_a), errors="coerce")
    fio2 = pd.to_numeric(data.get(source_col_b), errors="coerce")
    
    # CRITICAL FIX: Normalize FiO2 unit if provided as fraction (0–1)
    # This prevents PaFi from being inflated by 100x when FiO2 is stored as decimal
    from ..utils.declared_units import UndeclaredUnitError, declared_fio2_unit

    fio2_unit = declared_fio2_unit((ctx.kwargs or {}).get("fio2_unit"), site=f"concept.callbacks.{output_col}")
    if fio2_unit == "fraction":
        # Explicitly specified as fraction, convert to percentage
        fio2 = fio2 * 100.0
    elif fio2_unit is None:
        # Undeclared: a batch whose values are mostly at most 1 used to be
        # rescaled as a whole. That share depends on which rows share the
        # batch, so it now refuses; the per-row guard below still converts an
        # isolated fraction (lead-r13 magnitude/format sweep #7; it never fired
        # on the six-database sample).
        non_null = fio2.dropna()
        if len(non_null) > 0 and (non_null.le(1.0).mean() > 0.5):
            raise UndeclaredUnitError(
                reason="fio2_unit_undeclared", quantity="fio2",
                site=f"concept.callbacks.{output_col}",
                detail=(
                    f"{int(non_null.le(1.0).sum())} of {len(non_null)} FiO2 values are at most 1; "
                    "pass fio2_unit='fraction' or 'percentage'"
                ),
            )
    
    # Physiological guards (2026-07): make P/F (and S/F) robust to per-database
    # FiO2 unit inconsistencies (AUMC/SIC/HiRID raw or mixed values) and PaO2
    # outliers. Without these the ratio has a non-physiological tail (P/F>800).
    #  1. row-wise convert any residual FiO2 fraction (0.15-1.0] to percent
    #  2. drop FiO2 outside the physiological 21-100% window
    #  3. drop non-physiological ratios (<0 or >800)
    fio2 = fio2.mask((fio2 > 0.15) & (fio2 <= 1.0), fio2 * 100.0)
    fio2 = fio2.where((fio2 >= 21) & (fio2 <= 100))
    invalid_observed = data.get("fio2_observed", False) & fio2.isna()
    if isinstance(invalid_observed, pd.Series):
        data.loc[invalid_observed, "fio2_assessment_reason"] = "fio2_out_of_range"
    # Calculate ratio: pafi/safi = 100 * po2/o2sat / fio2
    ratio = 100 * o2 / fio2
    data[output_col] = ratio.where((ratio >= 0) & (ratio <= 800))
    
    # Keep only essential columns (like R's rm_cols)
    provenance_cols = [
        col
        for col in ("fio2_observed", "fio2_imputed", "fio2_assessment_reason")
        if col in data.columns
    ]
    cols = id_columns + ([index_column] if index_column else []) + [output_col] + provenance_cols
    frame = data[cols]
    
    return _as_icutbl(frame.reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column=output_col)

def _callback_supp_o2(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """
    Supplemental oxygen: ventilated, FiO2 > 21 %, or (where a database declares
    the ``o2_flow`` input) an oxygen device flow > 0 L/min.

    R ricu logic:
    res <- merge(res[[fio2_var]], expand(res[[vent_var]], aggregate = "any"), all = TRUE)
    res <- res[, c("supp_o2", vent_var, fio2_var) := list(
      is_true(get(vent_var) | get(fio2_var) > 21), NULL, NULL
    )]
    
    Key points:
    1. expand() only expands vent_ind windows to hourly points WITHIN the window
    2. merge(all=TRUE) is a full outer join
    3. is_true() only keeps TRUE values
    """
    vent_tbl = tables["vent_ind"]
    fio2_tbl = tables["fio2"]
    
    # Get fio2 data - this provides the base timeline
    fio2_df = fio2_tbl.data.copy()
    fio2_index = fio2_tbl.index_column or "charttime"
    
    # Detect ID columns
    id_columns = fio2_tbl.id_columns if hasattr(fio2_tbl, 'id_columns') and fio2_tbl.id_columns else []
    if not id_columns:
        id_columns = [c for c in fio2_df.columns if c in ['stay_id', 'patientunitstayid', 'admissionid', 'patientid', 'icustay_id', 'CaseID']]
    
    # Expand vent_ind WinTbl to hourly points WITHIN windows only (vectorized)
    if isinstance(vent_tbl, WinTbl):
        vent_df = vent_tbl.data.copy()
        vent_id_cols = vent_tbl.id_vars if hasattr(vent_tbl, 'id_vars') else id_columns
        start_col = vent_tbl.index_var if hasattr(vent_tbl, 'index_var') else "starttime"
        dur_col = vent_tbl.dur_var if hasattr(vent_tbl, 'dur_var') else "dur_var"
        
        vent_df = _expand_wintbl_to_hourly(vent_df, vent_id_cols, start_col, dur_col, fio2_index)
    else:
        vent_df = vent_tbl.data.copy()
        vent_index = vent_tbl.index_column if hasattr(vent_tbl, 'index_column') and vent_tbl.index_column else fio2_index
        # Rename vent index to match fio2
        if vent_index != fio2_index and vent_index in vent_df.columns:
            vent_df = vent_df.rename(columns={vent_index: fio2_index})
        # Find vent_ind column
        if 'vent_ind' not in vent_df.columns:
            for col in vent_df.columns:
                if col not in id_columns and col != fio2_index:
                    vent_df = vent_df.rename(columns={col: 'vent_ind'})
                    break
    
    # Prepare fio2 - find value column
    if 'fio2' not in fio2_df.columns:
        for col in fio2_df.columns:
            if col not in id_columns and col != fio2_index:
                fio2_df = fio2_df.rename(columns={col: 'fio2'})
                break
    
    # Ensure numeric fio2
    fio2_df['fio2'] = pd.to_numeric(fio2_df['fio2'], errors='coerce')
    
    # Merge with full outer join (R: merge(..., all=TRUE))
    merge_cols = [c for c in id_columns if c in vent_df.columns and c in fio2_df.columns] + [fio2_index]
    merge_cols = [c for c in merge_cols if c in vent_df.columns and c in fio2_df.columns]
    
    if fio2_df.empty:
        result = vent_df.copy()
        result["fio2"] = pd.Series(index=result.index, dtype="float64")
    elif vent_df.empty:
        result = fio2_df.copy()
        result["vent_ind"] = False
    elif merge_cols:
        result = pd.merge(fio2_df, vent_df, on=merge_cols, how='outer')
    else:
        result = pd.merge(fio2_df, vent_df, on=[fio2_index], how='outer')
    
    # Fill NaN values
    result['vent_ind'] = result['vent_ind'].fillna(False)
    result['fio2'] = result['fio2'].fillna(21.0)
    
    # Calculate supp_o2: is_true(vent_ind | fio2 > 21)
    supp_mask = result['vent_ind'].astype(bool) | (result['fio2'] > 21.0)
    
    # R ricu's is_true() only keeps TRUE values
    result = result[supp_mask].copy()
    result['supp_o2'] = True
    
    # Select output columns
    output_cols = list(id_columns) + [fio2_index, 'supp_o2']
    result = result.reindex(columns=output_cols)

    # A database that declares an oxygen-flow input (sources.<db> concepts)
    # also counts any charted device flow > 0 L/min as supplemental oxygen.
    flow_tbl = tables.get("o2_flow")
    if flow_tbl is not None and not flow_tbl.data.empty:
        flow_rows = _positive_o2_flow_rows(flow_tbl, id_columns, fio2_index)
        if not flow_rows.empty:
            result = pd.concat([result, flow_rows[output_cols]], ignore_index=True)
    result = result.drop_duplicates()

    return _as_icutbl(result, id_columns=id_columns, index_column=fio2_index, value_column="supp_o2")


def _positive_o2_flow_rows(flow_tbl, id_columns, time_column: str) -> pd.DataFrame:
    """Rows (id, time, supp_o2=True) where an oxygen device flow is > 0."""
    df = flow_tbl.data
    index = flow_tbl.index_column if flow_tbl.index_column in df.columns else time_column
    value = flow_tbl.value_column if flow_tbl.value_column in df.columns else "o2_flow"
    flow = pd.to_numeric(df[value], errors="coerce")
    rows = df.loc[flow > 0, [*id_columns, index]].rename(columns={index: time_column})
    rows = rows.assign(supp_o2=True)
    return rows.reset_index(drop=True)

def _callback_supp_o2_aumc(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """AUMC-specific supplemental oxygen callback.

    AUMC database lacks FiO2 data (itemid 12279 is empty), so we rely only on
    mechanical ventilation indicator to determine supplemental oxygen use.
    """
    vent_tbl = tables["vent_ind"]

    # Handle ID and time columns
    id_columns = vent_tbl.id_columns or []
    index_column = vent_tbl.index_column or "starttime"
    vent_col = vent_tbl.value_column or "vent_ind"

    vent_df = vent_tbl.data.copy()

    # For AUMC, supplemental oxygen is equivalent to mechanical ventilation
    # since we don't have reliable FiO2 data
    vent_df["supp_o2"] = vent_df[vent_col].astype(bool)

    result_cols = id_columns + ([index_column] if index_column else []) + ["supp_o2"]
    result_df = vent_df[result_cols].reset_index(drop=True)

    return _as_icutbl(
        result_df,
        id_columns=id_columns,
        index_column=index_column,
        value_column="supp_o2"
    )

def _leveled_window_mask(df: pd.DataFrame, value_col: Optional[str]) -> pd.Series:
    """Keep the invasive ventilation windows of a mech_vent WinTbl.

    vent_ind is invasive ventilation: a 'noninvasive' window stays a
    mech_vent level but is not vent_ind, and a window whose level a source
    mapped to NA (HiRID airway code 6, '-', no airway) is not ventilation
    (2026-11-04 audit rounds 3 and 4, M R2-HIRID-28, R4-014/R4-022).  Each
    row is decided on its own level: keeping every window of a batch whose
    windows all lacked a level made the same row flip with batch composition
    (R4-066).  A table without a level column is kept whole.
    """
    # A WinTbl reports its index as value_column; the level is mech_vent.
    value_col = "mech_vent" if "mech_vent" in df.columns else (value_col or "mech_vent")
    if value_col not in df.columns:
        return pd.Series(True, index=df.index)
    level = df[value_col].astype("string").str.strip().str.lower()
    return level.eq("invasive").fillna(False).astype(bool)


#: Ventilator evidence in HiRID: PEEP above zero with a measured end-tidal
#: CO2 or tidal volume in the same hour.
_HIRID_VENT_EVIDENCE = ("peep", ("etco2", "tidal_vol"))
_HIRID_VENT_BRIDGE_HOURS = 8


def _hirid_bridge_ventilator_evidence(airway: ICUTable, ctx, id_col: str, time_column: str) -> ICUTable:
    """R5C-HIRID-004: exact airway windows seed bridges; explicit states stop them."""
    from .hirid_ventilation import airway_hours, ventilator_evidence

    if ctx.resolver is None:
        evidence = pd.DataFrame(columns=[id_col, "hour"])
        barriers = pd.DataFrame(columns=[id_col, "start", "end"])
    else:
        evidence, barriers = ventilator_evidence(ctx, id_col)
    out = airway_hours(airway, evidence, barriers, id_col=id_col, time_col=time_column,
                       max_gap_hours=_HIRID_VENT_BRIDGE_HOURS)
    out["vent_ind"] = True
    return _as_icutbl(out, id_columns=[id_col], index_column=time_column, value_column="vent_ind")


def _callback_vent_ind(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    from ..io.ts_utils import expand

    interval = ctx.interval or pd.Timedelta(hours=1)
    if not isinstance(interval, pd.Timedelta):
        interval = pd.to_timedelta(interval)

    match_win = ctx.kwargs.get("match_win", pd.Timedelta(hours=6))
    if not isinstance(match_win, pd.Timedelta):
        match_win = pd.to_timedelta(match_win)

    min_length = ctx.kwargs.get("min_length", pd.Timedelta(minutes=30))
    if not isinstance(min_length, pd.Timedelta):
        min_length = pd.to_timedelta(min_length)

    relevant_tables = {
        name: tbl
        for name, tbl in tables.items()
        if name in {"vent_start", "vent_end", "mech_vent"} and tbl is not None
    }

    if not relevant_tables:
        raise ValueError("vent_ind requires vent_start or mech_vent concept data")

    id_columns, _, converted = _assert_shared_schema(relevant_tables, ctx=ctx, convert_ids=True)
    if converted:
        for name in list(relevant_tables.keys()):
            if name in converted:
                relevant_tables[name] = converted[name]

    id_columns = id_columns or []

    start_tbl = relevant_tables.get("vent_start")
    end_tbl = relevant_tables.get("vent_end")
    mech_tbl = relevant_tables.get("mech_vent")

    time_column = (
        (start_tbl.index_column if start_tbl and start_tbl.index_column else None)
        or (mech_tbl.index_column if mech_tbl and mech_tbl.index_column else None)
        or "time"
    )

    def _empty_result() -> ICUTable:
        cols = list(id_columns)
        if time_column:
            cols.append(time_column)
        cols.append("vent_ind")
        frame = pd.DataFrame(columns=cols)
        return _as_icutbl(frame, id_columns=id_columns, index_column=time_column, value_column="vent_ind")

    def _relative_hours(frame: pd.DataFrame, column: str) -> pd.Series:
        """Convert heterogeneous time columns to hours since ICU admission."""
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_numeric(series, errors="coerce")
        if not hasattr(ctx, "resolver") or not hasattr(ctx.resolver, "_align_time_to_admission"):
            return pd.Series(np.nan, index=series.index)
        if not id_columns:
            return pd.Series(np.nan, index=series.index)
        helper = frame[list(id_columns) + [column]].copy()
        helper = helper.rename(columns={column: "__time"})
        aligned = ctx.resolver._align_time_to_admission(  # type: ignore[attr-defined]
            helper,
            ctx.data_source,
            list(id_columns),
            "__time",
        )
        return aligned["__time"]

    def _coerce_time(series: pd.Series):
        if pd.api.types.is_datetime64_any_dtype(series):
            clean = pd.to_datetime(series, errors="coerce").dt.tz_localize(None)
            return clean, lambda values: values
        if pd.api.types.is_timedelta64_dtype(series):
            base = pd.Timestamp("1970-01-01")
            clean = base + series
            return clean, lambda values: (values - base)
        base = pd.Timestamp("1970-01-01")
        numeric = pd.to_numeric(series, errors="coerce")
        clean = base + pd.to_timedelta(numeric, unit="h")
        return clean, lambda values: (values - base).dt.total_seconds() / 3600.0

    def _coerce_duration(series: pd.Series, unit: Optional[str] = None) -> pd.Series:
        # A unit-less pd.to_timedelta reads numbers as nanoseconds, and the
        # result is non-null, so no fallback ever corrected it.  Numbers take
        # their declared unit; without one the window fails closed (typed,
        # reason duration_unit_undeclared).  Timedeltas pass through.
        from ..table.duration import duration_series_to_timedelta

        if pd.api.types.is_timedelta64_dtype(series):
            return series
        if pd.to_numeric(series, errors="coerce").notna().any():
            return duration_series_to_timedelta(
                series, unit, column=str(series.name or "dur_var"), concept="vent_ind"
            )
        return pd.to_timedelta(series, errors="coerce")

    def _expand_windows(window_df: pd.DataFrame, revert_fn) -> ICUTable:
        if window_df.empty:
            return _empty_result()

        work = window_df.copy()
        work["vent_dur_td"] = _coerce_duration(work["vent_dur_td"]).fillna(match_win)
        work = work.dropna(subset=["_start_dt", "vent_dur_td"])
        if work.empty:
            return _empty_result()

        # R5 occupancy uses the true half-open interval, including negative
        # windows. A pre-admission stop must never be stretched to admission.
        work["_end_dt"] = work["_start_dt"] + work["vent_dur_td"]
        
        expanded = expand(
            work,
            start_var="_start_dt",
            end_var="_end_dt",
            step_size=interval,
            id_cols=id_columns,
            keep_vars=None,
            end_inclusive=False,
        )
        if expanded.empty:
            return _empty_result()

        expanded = expanded.rename(columns={"_start_dt": time_column})
        if revert_fn is not None:
            expanded[time_column] = revert_fn(expanded[time_column])
        expanded["vent_ind"] = True

        group_cols = list(id_columns) + [time_column]
        expanded = expanded.groupby(group_cols, as_index=False)["vent_ind"].any()
        expanded = expanded.reset_index(drop=True)
        return _as_icutbl(expanded, id_columns=id_columns, index_column=time_column, value_column="vent_ind")

    def _windows_from_mech_as_wintbl(mech: ICUTable | WinTbl) -> Optional[WinTbl]:
        """Return win_tbl format for mech_vent data (matching R ricu behavior).
        
        R ricu's vent_ind callback with mech_vent:
        1. vent_ind = !is.na(mech_vent)
        2. change_interval(res, final_int)
        3. return res (preserves win_tbl format with starttime + dur_var)
        """
        df = mech.data.copy()
        if df.empty:
            return None

        # 🔧 FIX 2026-03-10: For WinTbl mech_vent, every row IS a ventilation window
        # by definition. R ricu: vent_ind = rep(TRUE, .N) — ignore the value column.
        # The mech_vent value may be NaN (e.g., MIIV procedureevents), but the row's
        # existence means mechanical ventilation is happening.
        if isinstance(mech, WinTbl):
            vent_mask = _leveled_window_mask(df, getattr(mech, 'value_column', None))
        else:
            value_col = "mech_vent"
            if hasattr(mech, 'value_column') and mech.value_column:
                value_col = mech.value_column
            if value_col in df.columns:
                df["vent_flag"] = pd.Series(df[value_col]).fillna(False)
                if df["vent_flag"].dtype == bool:
                    vent_mask = df["vent_flag"]
                else:
                    vent_mask = ~df["vent_flag"].isin([False, 0, "0", "false", "False", "none", None])
            else:
                vent_mask = pd.Series(True, index=df.index)

        df = df[vent_mask]
        if df.empty:
            return None

        # 获取时间列和持续时间列
        # 🔧 FIX 2025-02-14: WinTbl uses index_var, ICUTable uses index_column
        if isinstance(mech, WinTbl):
            idx_col = mech.index_var
        elif hasattr(mech, 'index_column') and mech.index_column:
            idx_col = mech.index_column
        else:
            idx_col = None
        if idx_col is None or idx_col not in df.columns:
            for candidate in ["charttime", "starttime", "time"]:
                if candidate in df.columns:
                    idx_col = candidate
                    break
        if idx_col not in df.columns:
            return None

        # 获取 dur_var 列
        dur_col = None
        if isinstance(mech, WinTbl) and mech.dur_var and mech.dur_var in df.columns:
            dur_col = mech.dur_var
        else:
            # 🔧 FIX 2025-02-14: Check for 'dur_var' column first (R ricu naming convention)
            for candidate in ["dur_var", "mech_vent_dur", "duration", "dur", "endtime", "end_time", "stop", "end"]:
                if candidate in df.columns:
                    dur_col = candidate
                    break

        # 🔧 FIX: 转换时间为相对小时数
        time_values = df[idx_col]
        if pd.api.types.is_datetime64_any_dtype(time_values):
            # 需要转换为相对小时数
            time_hours = _relative_hours(df, idx_col)
        elif pd.api.types.is_timedelta64_dtype(time_values):
            time_hours = time_values.dt.total_seconds() / 3600.0
        else:
            time_hours = pd.to_numeric(time_values, errors="coerce")

        # 🔧 FIX: dur_var must be in HOURS to match start_time unit (hours)
        # After _align_time_to_admission, numeric dur_var from concept loading is already in hours.
        # For timedelta and match_win fallback, convert to hours explicitly.
        if dur_col is not None:
            dur_values = df[dur_col]
            if pd.api.types.is_timedelta64_dtype(dur_values):
                dur_hours = dur_values.dt.total_seconds() / 3600.0
            else:
                # dur_var already converted to hours by _align_time_to_admission
                dur_hours = pd.to_numeric(dur_values, errors="coerce")
        else:
            # 默认持续时间为 match_win（转换为小时）
            dur_hours = match_win.total_seconds() / 3600.0

        # 🔧 创建 win_tbl 格式输出
        result_df = pd.DataFrame()
        for col in id_columns:
            if col in df.columns:
                result_df[col] = df[col].values
        result_df["starttime"] = time_hours.values
        result_df["dur_var"] = dur_hours if isinstance(dur_hours, (int, float)) else dur_hours.values
        result_df["vent_ind"] = True
        
        # Keep the exact start until expansion; flooring it while preserving
        # duration loses the last partial hour of a window such as [.8, 3.2).
        group_cols = list(id_columns) + ["starttime"]
        result_df = result_df.groupby(group_cols, as_index=False).agg({
            "dur_var": "max",
            "vent_ind": "any"
        }).reset_index(drop=True)

        from ..table.duration import UNIT_HOURS, set_dur_var_unit

        set_dur_var_unit(result_df, UNIT_HOURS)
        return WinTbl(
            data=result_df,
            id_vars=list(id_columns),
            index_var="starttime",
            dur_var="dur_var",
            interval=interval,  # the callback's grid, never derived from rows
        )

    def _windows_from_mech(mech: ICUTable | WinTbl) -> Optional[ICUTable]:
        df = mech.data.copy()
        if df.empty:
            return None

        # 🔧 FIX 2026-03-10: For WinTbl, every row IS a ventilation window by definition.
        if isinstance(mech, WinTbl):
            vent_mask = _leveled_window_mask(df, getattr(mech, 'value_column', None))
        else:
            value_col = getattr(mech, 'value_column', None) or "mech_vent"
            if value_col in df.columns:
                df["vent_flag"] = pd.Series(df[value_col]).fillna(False)
                if df["vent_flag"].dtype == bool:
                    vent_mask = df["vent_flag"]
                else:
                    vent_mask = ~df["vent_flag"].isin([False, 0, "0", "false", "False", "none", None])
                # Levelled points (eICU evidence, expanded windows) count as
                # vent_ind only when invasive, as windows do (R4-014/R4-022).
                levels = df[value_col].astype("string").str.strip().str.lower()
                if levels.isin(["invasive", "noninvasive"]).any():
                    vent_mask = vent_mask & levels.eq("invasive").fillna(False)
            else:
                vent_mask = pd.Series(True, index=df.index)

        df = df[vent_mask]
        if df.empty:
            return None

        idx_col = mech.index_column or mech.index_var or time_column
        if idx_col not in df.columns:
            for candidate in ["charttime", "starttime", "time"]:
                if candidate in df.columns:
                    idx_col = candidate
                    break
        if idx_col not in df.columns:
            return None

        # 🔧 CRITICAL FIX 2024-12-16: Check if mech_vent is already expanded
        # R ricu behavior: if mech_vent has data, use it directly as vent_ind = !is.na(mech_vent)
        # Do NOT re-expand already-expanded data!
        #
        # Detection: if mech_vent has NO duration/endtime columns, it's already expanded
        duration_cols = [col for col in ("mech_vent_dur", "duration", "dur", "endtime", "end_time", "stop", "end") 
                        if col in df.columns]
        
        if not duration_cols:
            # Already expanded - just set vent_ind = True for all rows
            result = df[[idx_col] + id_columns].copy()
            result["vent_ind"] = True
            result = result.rename(columns={idx_col: time_column})
            
            # Group by ID and time to remove duplicates
            group_cols = list(id_columns) + [time_column]
            result = result.groupby(group_cols, as_index=False)["vent_ind"].any()
            result = result.reset_index(drop=True)
            return _as_icutbl(result, id_columns=id_columns, index_column=time_column, value_column="vent_ind")

        # Not expanded yet - need to expand windows
        start_times, revert_fn = _coerce_time(df[idx_col])
        start_hours = _relative_hours(df, idx_col)
        df = df.assign(_start_dt=start_times, _start_hours=start_hours).dropna(subset=["_start_dt", "_start_hours"])
        if df.empty:
            return None
        start_hours = df["_start_hours"]

        dur_series: Optional[pd.Series] = None
        dur_unit: Optional[str] = None
        if isinstance(mech, WinTbl) and mech.dur_var and mech.dur_var in df.columns:
            from ..table.duration import get_dur_var_unit

            dur_series = df[mech.dur_var]
            dur_unit = get_dur_var_unit(mech.data)
        else:
            # 🔥 首先检查 mech_vent_dur 列（MIMIC-IV mech_vent 使用这个列名）
            dur_col = next(
                (col for col in ("mech_vent_dur", "duration", "dur") if col in df.columns),
                None,
            )
            if dur_col is not None:
                # 🔧 FIX: 根据列类型决定如何转换
                col_data = df[dur_col]
                
                # Case 1: 如果已经是 timedelta 类型（MIIV），直接使用
                if pd.api.types.is_timedelta64_dtype(col_data):
                    dur_series = col_data
                else:
                    # Case 2: 数值类型（AUMC/eICU 经过 concept.py 转换后是小时）
                    # 需要指定单位为小时
                    dur_values = pd.to_numeric(col_data, errors="coerce")
                    dur_series = pd.to_timedelta(dur_values, unit="h")
            else:
                # 其次检查 endtime 列
                end_col = next(
                    (col for col in ("endtime", "end_time", "stop", "end") if col in df.columns),
                    None,
                )
                if end_col is not None:
                    end_hours = _relative_hours(df, end_col)
                    dur_hours = end_hours - start_hours
                    dur_series = pd.to_timedelta(dur_hours, unit="h")

        if dur_series is None:
            dur_series = pd.Series(match_win, index=df.index)

        dur_series = _coerce_duration(dur_series, dur_unit).fillna(match_win)

        window_df = df[id_columns + ["_start_dt"]].copy()
        window_df["vent_dur_td"] = dur_series.values
        return _expand_windows(window_df, revert_fn)

    def _windows_from_events(start: ICUTable, end: Optional[ICUTable]) -> ICUTable:
        start_df = start.data.copy()
        val_col = start.value_column or "vent_start"
        if val_col in start_df.columns:
            start_df = start_df[pd.to_numeric(start_df[val_col], errors="coerce").fillna(0).astype(bool)]
        if start_df.empty:
            return _empty_result()

        idx_col = start.index_column or time_column
        if idx_col not in start_df.columns:
            for candidate in ["charttime", "starttime", "time"]:
                if candidate in start_df.columns:
                    idx_col = candidate
                    break
        if idx_col not in start_df.columns:
            return _empty_result()

        start_times, revert_fn = _coerce_time(start_df[idx_col])
        start_df = start_df.assign(_start_dt=start_times).dropna(subset=["_start_dt"])
        if start_df.empty:
            return _empty_result()

        if end is not None and not end.data.empty:
            end_df = end.data.copy()
            end_col = end.value_column or "vent_end"
            if end_col in end_df.columns:
                end_df = end_df[pd.to_numeric(end_df[end_col], errors="coerce").fillna(0).astype(bool)]
            if not end_df.empty:
                end_idx = end.index_column or idx_col
                if end_idx not in end_df.columns:
                    for candidate in ["endtime", "charttime", "time"]:
                        if candidate in end_df.columns:
                            end_idx = candidate
                            break
                end_times, _ = _coerce_time(end_df[end_idx])
                end_df = end_df.assign(_end_dt=end_times).dropna(subset=["_end_dt"])
            else:
                end_df = None
        else:
            end_df = None

        sort_cols = ["_start_dt"]
        if id_columns:
            sort_cols += list(id_columns)
        start_sorted = start_df.sort_values(sort_cols).reset_index(drop=True)

        if end_df is not None and not end_df.empty:
            end_sort_cols = ["_end_dt"]
            if id_columns:
                end_sort_cols += list(id_columns)
            end_sorted = end_df.sort_values(end_sort_cols).reset_index(drop=True)
            merge_kwargs = {
                "left_on": "_start_dt",
                "right_on": "_end_dt",
                "direction": "forward",
                "tolerance": match_win,
            }
            if id_columns:
                merge_kwargs["by"] = id_columns
                # 2026-05-19 fix: merge_asof's `by` columns must have
                # identical dtypes on both sides. MIMIC-III vent_ind /
                # sep3 / sofa hit this when one event table had NaN-
                # bearing icustay_id (float64) and the other was clean
                # int64. Promote to nullable Int64 so both sides match.
                for kc in id_columns:
                    if kc not in start_sorted.columns or kc not in end_sorted.columns:
                        continue
                    l_dt = start_sorted[kc].dtype
                    r_dt = end_sorted[kc].dtype
                    if l_dt == r_dt:
                        continue
                    if (pd.api.types.is_integer_dtype(l_dt) and pd.api.types.is_float_dtype(r_dt)) \
                       or (pd.api.types.is_float_dtype(l_dt) and pd.api.types.is_integer_dtype(r_dt)):
                        try:
                            start_sorted[kc] = start_sorted[kc].astype('Int64')
                            end_sorted = end_sorted.assign(**{kc: end_sorted[kc].astype('Int64')})
                        except Exception:
                            start_sorted[kc] = start_sorted[kc].astype('float64')
                            end_sorted = end_sorted.assign(**{kc: end_sorted[kc].astype('float64')})
            merged = pd.merge_asof(start_sorted, end_sorted[id_columns + ["_end_dt"]], **merge_kwargs)
            # ricu's calc_dur returned start + match_win for a start with no
            # matching end, i.e. an end time used as a duration, so a start at
            # hour 40 ran to hour 86.  An unmatched start lasts match_win
            # (2026-11-04 audit round 3, ricu-bug sweep).
            matched_mask = merged["_end_dt"].notna()
            merged["vent_dur_td"] = pd.Series(match_win, index=merged.index)
            if matched_mask.any():
                matched_dur = merged.loc[matched_mask, "_end_dt"] - merged.loc[matched_mask, "_start_dt"]
                merged.loc[matched_mask, "vent_dur_td"] = matched_dur.values
        else:
            merged = start_sorted.copy()
            merged["vent_dur_td"] = pd.Series(match_win, index=merged.index)

        # 🔧 FIX 2024-11-30: Match R ricu's min_length filter
        # R ricu code: res <- res[get(var) >= min_length, ]
        # This FILTERS OUT rows where dur < min_length, NOT clips them!
        # Example: start_hours=-7, dur = -7 + 6 = -1 hour → filtered out (not kept)
        # Previously we used clip() which would keep these rows with dur=min_length
        merged["vent_dur_td"] = pd.to_timedelta(merged["vent_dur_td"], errors="coerce")
        merged = merged[merged["vent_dur_td"] >= min_length]
        if merged.empty:
            return _empty_result()

        window_df = merged[id_columns + ["_start_dt", "vent_dur_td"]].copy()
        return _expand_windows(window_df, revert_fn)

    def _normalize_result(result: Optional[ICUTable]) -> Optional[ICUTable]:
        if result is None:
            return None
        if getattr(result, "data", pd.DataFrame()).empty:
            return None
        return result

    database_name = str(
        getattr(getattr(ctx.data_source, "config", None), "name", "") or ""
    ).lower()

    if database_name == "aumc" and mech_tbl is not None:
        from .aumc_intervals import ventilation_indicator

        return ventilation_indicator(mech_tbl, interval) if not mech_tbl.data.empty else _empty_result()
    # SICdb sources already materialize exact positive-overlap hours (R5-SIC-003).
    # Keep the empty result too: no fallback may invent a six-hour episode.
    if database_name in {"sic", "sic_demo"} and mech_tbl is not None:
        return _normalize_result(_windows_from_mech(mech_tbl)) or _empty_result()

    # eICU's three mech_vent sources are deliberately point evidence only:
    # an invasive-airway start, a device charting row, or a treatment row.  None
    # has an auditable stop time.  The generic R-compatible WinTbl path below
    # fills a missing duration with ``match_win`` (six hours by default), which
    # would silently turn each observed point into a made-up ventilation spell.
    # Keep those rows as ICUTable points so downstream callbacks may use only a
    # contemporaneous observation and can never infer continuity from it.
    if database_name in {"eicu", "eicu_demo"}:
        # Do not let the result depend on which stays happen to share a batch.
        # A missing dependency means the catalog/loader contract is broken; an
        # observed-but-empty dependency simply means that batch has no evidence.
        # In neither case may eICU fall back to the legacy vent_start/end path.
        if mech_tbl is None:
            raise ValueError(
                "eICU vent_ind requires the point-evidence mech_vent dependency"
            )
        eicu_duration_columns = {
            "dur_var",
            "mech_vent_dur",
            "duration",
            "dur",
            "endtime",
            "end_time",
            "stop",
            "end",
        }.intersection(mech_tbl.data.columns)
        if isinstance(mech_tbl, WinTbl) or eicu_duration_columns:
            raise ValueError(
                "eICU mech_vent point-evidence contract received an interval; "
                "review the source semantics before deriving vent_ind"
            )
        # Point evidence and respiratoryCare intervals become windows, bridging
        # gaps of at most eight hours (2026-11-04 audit round 3, R3-05).
        from .eicu_ventilation_windows import bridge_hours, cut_hours_at_barriers, load_care_intervals

        id_column = id_columns[0] if id_columns else "patientunitstayid"
        points = (
            None if mech_tbl.data.empty else _normalize_result(_windows_from_mech(mech_tbl))
        )
        point_frame = points.data if points is not None else pd.DataFrame()
        point_hours = pd.DataFrame(
            {
                id_column: point_frame.get(id_column, pd.Series(dtype="int64")),
                "hour": np.floor(
                    pd.to_numeric(point_frame.get(time_column, pd.Series(dtype="float64")), errors="coerce")
                ),
            }
        )
        stays = (
            list(ctx.patient_ids.get(id_column, []))
            if isinstance(ctx.patient_ids, dict)
            else list(ctx.patient_ids)
            if ctx.patient_ids is not None
            else pd.unique(mech_tbl.data[id_column].dropna()).tolist()
            if id_column in mech_tbl.data.columns
            else []
        )
        intervals = load_care_intervals(ctx.data_source, stays)
        hours = bridge_hours(point_hours, intervals, id_column=id_column)
        hours = cut_hours_at_barriers(hours, point_hours, intervals, ctx.data_source, stays, id_column)
        if hours.empty:
            return _empty_result()
        hours = hours.rename(columns={"hour": time_column})
        hours[time_column] = hours[time_column].astype("float64")
        hours["vent_ind"] = True
        return _as_icutbl(hours, id_columns=[id_column], index_column=time_column, value_column="vent_ind")

    # 🔥 R ricu vent_ind 逻辑:
    # 如果 mech_vent 有数据 → 只使用 mech_vent，返回 win_tbl 格式
    # 否则 → 使用 vent_start + vent_end 匹配，返回 win_tbl 格式
    # 
    # 🔧 CRITICAL FIX 2025-02-14: R ricu returns win_tbl format, NOT expanded ts_tbl!
    # Gold standard: stay_id, starttime, dur_var, vent_ind
    # EasyICU was: stay_id, charttime, vent_ind (expanded hourly)
    # 
    # 参考 R 代码:
    #   if (has_rows(res[[3L]])) {  # mech_vent
    #     res <- res[[3L]][, c("vent_ind", "mech_vent") := ...]
    #     res <- change_interval(res, final_int, by_ref = TRUE)
    #     return(res)  # Returns win_tbl format (mech_vent is already win_tbl)
    #   }
    
    # HiRID airway records leave ventilated hours uncovered; bridge them with
    # ventilator evidence (2026-11-04 audit round 4, R4-031).
    if (
        database_name == "hirid"
        and mech_tbl is not None
        and not mech_tbl.data.empty
        and id_columns
    ):
        return _hirid_bridge_ventilator_evidence(mech_tbl, ctx, id_columns[0], time_column)

    # 🔧 PRIORITY: Try win_tbl format first (matches R ricu behavior)
    if mech_tbl is not None and not mech_tbl.data.empty:
        wintbl_result = _windows_from_mech_as_wintbl(mech_tbl)
        if wintbl_result is not None and not wintbl_result.data.empty:
            return wintbl_result
    
    # Fallback to expanded format if win_tbl not available
    mech_result = None
    if mech_tbl is not None and not mech_tbl.data.empty:
        mech_result = _normalize_result(_windows_from_mech(mech_tbl))
    
    # 🔥 关键修复: 如果 mech_vent 有结果，直接返回，不合并 vent_start/vent_end
    if mech_result is not None:
        return mech_result

    # 只有当 mech_vent 没有数据时，才使用 vent_start/vent_end
    event_result = None
    if start_tbl is not None and not start_tbl.data.empty:
        event_result = _normalize_result(_windows_from_events(start_tbl, end_tbl))

    if event_result is None:
        return _empty_result()

    return event_result

def _callback_urine_output_evidence(tables, ctx):
    """Select a urine sidecar as a separately requestable output column."""
    table = next(iter(tables.values()))
    keys = list(table.id_columns) + ([table.index_column] if table.index_column else [])
    frame = table.data.reindex(columns=keys + [ctx.concept_name]).copy()
    return _as_icutbl(frame, id_columns=table.id_columns, index_column=table.index_column,
                      value_column=ctx.concept_name)


def _callback_urine24_est(tables, ctx):
    """Select the explicit partial-coverage estimate produced with urine24."""
    table = tables["urine24"]
    keys = list(table.id_columns) + ([table.index_column] if table.index_column else [])
    return _as_icutbl(table.data.reindex(columns=keys + ["urine24_est", "urine24_est_available_at"]).copy(), id_columns=table.id_columns,
                      index_column=table.index_column, value_column="urine24_est")


def _callback_urine24(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Measured daily volume, explicit partial estimate, coverage and availability.

    Preserve retrospective event-grid apportioning. Only complete 24-hour
    coverage publishes urine24; min_win gates the separate daily estimate.
    HiRID rates use exact collection intervals with the same >12 h rejection.
    """
    # A caller that did not pass urine gets it the way the recursive loader
    # passes it: on the requested interval (ricu 0.6.3 ``urine24``:
    # ``collect_dots("urine", interval, ...)``), whether or not the raw cache is
    # warm (B-CACHE-WARMTH).
    if "urine" not in tables:
        try:
            tables.update(ctx.resolver.load_callback_inputs(
                getattr(ctx, "concept_name", None) or "urine24", ["urine"], ctx.data_source,
                ctx.patient_ids, ctx.interval,
            ))
        except (KeyError, ValueError) as exc:
            # A failed urine load is not a stay without urine output.
            raise RuntimeError(
                f"urine24_urine_load_failed: ({type(exc).__name__}: {exc})"
            ) from exc
    
    urine_tbl = _ensure_time_index(tables["urine"])
    interval = ctx.interval or pd.Timedelta(hours=1)
    
    df = urine_tbl.data.copy()
    key_cols = list(urine_tbl.id_columns) + [urine_tbl.index_column]
    if df.empty:
        cols = key_cols + DAILY_COLUMNS
        return _as_icutbl(pd.DataFrame(columns=cols), id_columns=urine_tbl.id_columns, index_column=urine_tbl.index_column, value_column="urine24")

    # Prepare columns
    urine_col = urine_tbl.value_column or "urine"
    time_col = urine_tbl.index_column
    id_cols = list(urine_tbl.id_columns) if urine_tbl.id_columns else []
    
    if urine_col not in df.columns:
        df[urine_col] = np.nan
    df[urine_col] = pd.to_numeric(df[urine_col], errors="coerce")

    source_name = getattr(getattr(ctx.data_source, "config", None), "name", "")
    df = df.dropna(subset=[urine_col])
    interval_hours = interval.total_seconds() / 3600.0
    min_cov_hours = pd.Timedelta(ctx.kwargs.get("min_win", pd.Timedelta(hours=18))).total_seconds() / 3600.0
    max_gap_hours = pd.Timedelta(ctx.kwargs.get("max_gap", pd.Timedelta(hours=12))).total_seconds() / 3600.0

    is_numeric_time = pd.api.types.is_numeric_dtype(df[time_col])
    work = df[id_cols + [time_col, urine_col]].copy()
    for receipt in ('_urine_available_at', '_urine_gap_h'):
        if receipt in df:
            work[receipt] = df[receipt]
    origin = None
    if is_numeric_time:
        # Concept-layer numeric axes are relative hours in every database.
        time_unit_hours = 1.0
        work["_t"] = pd.to_numeric(work[time_col], errors="coerce").astype(np.float64)
    elif pd.api.types.is_timedelta64_dtype(work[time_col]):
        work["_t"] = work[time_col] / pd.Timedelta(hours=1)
    else:
        stamps = pd.to_datetime(work[time_col], errors="coerce")
        origin = stamps.min()
        work["_t"] = (stamps - origin) / pd.Timedelta(hours=1)
    key_cols = id_cols or ["_stay"]
    if not id_cols:
        work["_stay"] = 0
    work["_key"] = work.groupby(key_cols, sort=True, dropna=False).ngroup()

    window_steps = max(1, int(round(24.0 / interval_hours)))
    min_steps = min(window_steps, max(1, int(np.ceil(min_cov_hours / interval_hours - 1e-9))))
    cap_steps = max(1, int(np.floor(max_gap_hours / interval_hours + 1e-9)))
    if source_name == "hirid":
        batch = rate_daily(work, "_key", "_t", urine_col, minimum=min_cov_hours,
                           max_gap=max_gap_hours, rate_width=interval_hours)
    else:
        batch = _urine24_batch(
            work, "_key", "_t", urine_col, interval_hours, window_steps, min_steps, cap_steps
        )
    keys = work.drop_duplicates("_key").set_index("_key")[key_cols]
    result_df = batch.join(keys, on="_key")
    if is_numeric_time:
        result_df[time_col] = result_df["_t"] / time_unit_hours
    elif origin is None:
        result_df[time_col] = pd.to_timedelta(result_df["_t"], unit="h")
    else:
        result_df[time_col] = origin + pd.to_timedelta(result_df["_t"], unit="h")
    result_df = result_df[key_cols + [time_col, *DAILY_COLUMNS]]
    if not id_cols:
        result_df = result_df.drop(columns=["_stay"])
    
    output_cols = id_cols + [time_col, *DAILY_COLUMNS]
    available_cols = [c for c in output_cols if c in result_df.columns]
    
    return _as_icutbl(
        result_df[available_cols], 
        id_columns=urine_tbl.id_columns, 
        index_column=urine_tbl.index_column, 
        value_column="urine24"
    )


def _coerce_vaso_duration(
    series: pd.Series, *, keep_unit_strings: bool = False
) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(series):
        return series
    if pd.api.types.is_datetime64_any_dtype(series):
        from ..table.duration import DurationUnitError

        raise DurationUnitError(
            "vaso_ind received a datetime-typed duration; the producer must "
            "publish a timedelta or a numeric duration with a declared unit"
        )
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        hours = pd.to_timedelta(numeric, unit="h", errors="coerce")
        if keep_unit_strings and not pd.api.types.is_numeric_dtype(series):
            explicit = pd.to_timedelta(series.where(numeric.isna()), errors="coerce")
            return hours.fillna(explicit)
        return hours
    return pd.to_timedelta(series, errors="coerce")


def _callback_vaso_ind(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Vasopressor indicator: every hour an administration episode covers.

    Takes pmax(dopa_dur, norepi_dur, dobu_dur, epi_dur) per episode start and
    expands cells overlapping [start, start + duration). ricu's own callback used the
    duration as the end time (seq(start, duration)); that is not reproduced.
    """
    # Split boolean adjunct support (SOFA-2 vaso_ind) off first: it recurses with
    # the four duration tables only, so no database reads TRUE as a duration.
    if any(name == "other_vaso" or name.endswith("_rate") for name in tables):
        from .mimic_support import union_vaso_indicator

        return union_vaso_indicator(tables, ctx, _callback_vaso_ind)

    database = getattr(getattr(ctx.data_source, "config", None), "name", "")
    if database == "aumc":
        from .aumc_intervals import vaso_indicator

        return vaso_indicator(tables, ctx)

    # The duration tables are the ones loaded on the requested interval, as in
    # ricu 0.6.3 ``vaso_ind`` (``collect_dots(cnc, interval, ..., merge_dat =
    # TRUE)``). They were swapped for ungridded raw tables only when the raw
    # cache happened to hold them, so the indicator depended on cache warmth
    # (B-CACHE-WARMTH).
    convert_duration = partial(
        _coerce_vaso_duration, keep_unit_strings=database == "eicu"
    )
    max_duration = convert_duration if database == "eicu" else None
    merged, id_columns, index_column = _merge_tables(
        tables, ctx=ctx, max_duration_at_start=max_duration
    )
    time_col = index_column or "starttime"
    cols = list(id_columns) + ([time_col] if time_col else [])
    empty_cols = cols + ["vaso_ind"]
    if merged.empty or time_col not in merged.columns:
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=id_columns,
            index_column=time_col,
            value_column="vaso_ind",
        )

    vaso_cols = [col for col in merged.columns if col not in cols]
    if not vaso_cols:
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=id_columns,
            index_column=time_col,
            value_column="vaso_ind",
        )

    base_time = pd.Timestamp("2000-01-01")
    time_series = merged[time_col]
    time_is_numeric = pd.api.types.is_numeric_dtype(time_series)
    
    # 🔧 FIX 2025-01: Database-specific time units for vaso_ind
    # After _align_time_to_admission, all databases use hours for relative time
    numeric_unit = 'h'  # All databases use hours after _align_time_to_admission
    
    if time_is_numeric:
        numeric_time = pd.to_numeric(time_series, errors="coerce")
        merged["__start_dt"] = base_time + pd.to_timedelta(numeric_time, unit=numeric_unit)
    else:
        merged["__start_dt"] = pd.to_datetime(time_series, errors="coerce")

    for col in vaso_cols:
        merged[col] = convert_duration(merged[col])

    # 采用R ricu的pmax逻辑 - 对每行的所有duration取max,只有当某行至少有一个valid duration时才创建vaso_ind
    # R: res <- res[, c("vaso_ind", cnc) := list(pmax(get("dopa_dur"), .
    # 计算每行的max duration (跳过NA)
    merged["__max_duration"] = merged[vaso_cols].max(axis=1, skipna=True)
    
    # 将 duration 转换为小时数
    merged["__duration_hours"] = merged["__max_duration"].dt.total_seconds() / 3600
    # 获取 start 的小时数（相对于 base_time）
    merged["__start_hours"] = (merged["__start_dt"] - base_time).dt.total_seconds() / 3600
    
    # The shared overlap owner below discards zero-length intervals.
    valid_mask = (
        merged["__max_duration"].notna() & 
        (merged["__max_duration"] >= pd.Timedelta(0))
    )
    valid_rows = merged[valid_mask].copy()
    
    if valid_rows.empty:
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=id_columns,
            index_column=time_col,
            value_column="vaso_ind",
        )

    from .window_expansion import expand_wintbl_vectorized

    expanded = expand_wintbl_vectorized(
        valid_rows, idx_col="__start_hours", dur_col="__duration_hours",
        id_cols=list(id_columns), value_columns=[], interval_hours=1.,
    ).rename(columns={"__start_hours": time_col})
    if expanded.empty:
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=id_columns,
            index_column=time_col,
            value_column="vaso_ind",
        )

    result_cols = list(id_columns) + [time_col]
    expanded["vaso_ind"] = True
    
    # 去重（同一患者同一小时只保留一条记录）
    expanded = expanded.drop_duplicates(subset=list(id_columns) + [time_col] if id_columns else [time_col])
    
    result_cols = list(id_columns) + [time_col, "vaso_ind"] if id_columns else [time_col, "vaso_ind"]
    expanded = expanded[result_cols].reset_index(drop=True)
    return _as_icutbl(expanded, id_columns=id_columns, index_column=time_col, value_column="vaso_ind")

def _callback_vaso_ind_rate(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Vasopressor indicator based on rate data (alternative for eICU where duration calculation fails).

    This callback uses vasopressor rate data instead of duration data to determine
    when vasopressors were administered. It's specifically designed for eICU database
    where the duration calculation has issues.
    """
    merged, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    time_col = index_column or "starttime"
    cols = list(id_columns) + ([time_col] if time_col else [])
    empty_cols = cols + ["vaso_ind"]

    if merged.empty or time_col not in merged.columns:
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=id_columns,
            index_column=time_col,
            value_column="vaso_ind",
        )

    vaso_cols = [col for col in merged.columns if col not in cols]
    if not vaso_cols:
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=id_columns,
            index_column=time_col,
            value_column="vaso_ind",
        )

    # Create result data: for each time point where any vaso drug has rate > 0, set vaso_ind = True
    result_rows = []

    # Get unique time points
    merged[time_col].dropna().unique()

    # Get interval for time grid generation
    final_interval = ctx.interval
    if isinstance(final_interval, str):
        try:
            final_interval = pd.to_timedelta(final_interval)
        except Exception:
            final_interval = pd.Timedelta(hours=1)
    elif final_interval is None or final_interval <= pd.Timedelta(0):
        final_interval = pd.Timedelta(hours=1)

    # For each ID combination and time point, check if any vaso drug is active
    id_groups = merged[list(id_columns)].drop_duplicates() if id_columns else [pd.Series([None])]

    for _, id_group in id_groups.iterrows() if id_columns else [(None, None)]:
        # Filter data for this ID group
        if id_columns:
            mask = pd.Series([True] * len(merged))
            for col in id_columns:
                mask = mask & (merged[col] == id_group[col])
            group_data = merged[mask]
        else:
            group_data = merged

        if group_data.empty:
            continue

        # Get time range for this ID group
        min_time = group_data[time_col].min()
        max_time = group_data[time_col].max()

        if pd.isna(min_time) or pd.isna(max_time):
            continue

        # Create time grid
        if pd.api.types.is_numeric_dtype(group_data[time_col]):
            time_grid = np.arange(min_time, max_time + final_interval.total_seconds()/3600,
                                 final_interval.total_seconds()/3600)
        else:
            time_grid = pd.date_range(start=min_time, end=max_time, freq=final_interval)

        # For each time point, check if any vaso drug is active
        for time_point in time_grid:
            # Check if any vaso drug has rate > 0 at this time point (or nearest time)
            # Handle both numeric and datetime time columns
            if pd.api.types.is_numeric_dtype(group_data[time_col]):
                # Numeric time column
                time_diff = abs(group_data[time_col] - time_point)
                threshold = final_interval.total_seconds()/7200  # half interval
            else:
                # Datetime/timedelta time column
                # Convert time_point to timedelta if it's numeric hours
                if isinstance(time_point, (int, float)):
                    time_point_td = pd.Timedelta(hours=time_point)
                elif hasattr(time_point, 'total_seconds'):  # Already timedelta-like
                    time_point_td = time_point
                else:
                    # Try to convert from datetime string to timedelta (relative to some base)
                    try:
                        # Check if it's a datetime string that needs conversion
                        if isinstance(time_point, str) and ('-' in time_point or ':' in time_point):
                            # This looks like a datetime string, convert to timedelta relative to start of day
                            time_dt = pd.to_datetime(time_point)
                            time_point_td = pd.Timedelta(hours=time_dt.hour, minutes=time_dt.minute,
                                                      seconds=time_dt.second, microseconds=time_dt.microsecond)
                        else:
                            # Try direct timedelta conversion
                            time_point_td = pd.to_timedelta(time_point)
                    except Exception:
                        # If all conversions fail, use numeric conversion
                        time_point_td = pd.Timedelta(hours=float(str(time_point)))

                # Ensure both operands are timedelta for subtraction
                time_col_vals = pd.to_timedelta(group_data[time_col]) if not pd.api.types.is_timedelta64_dtype(group_data[time_col]) else group_data[time_col]
                time_diff = abs(time_col_vals - time_point_td)
                threshold = final_interval / 2

            time_mask = time_diff <= threshold
            nearby_data = group_data[time_mask]

            has_vaso = False
            for _, row in nearby_data.iterrows():
                for col in vaso_cols:
                    val = row.get(col)
                    if pd.notna(val) and float(val) > 0:
                        has_vaso = True
                        break
                if has_vaso:
                    break

            # Create result row
            result_row = {time_col: time_point, "vaso_ind": has_vaso}
            if id_columns:
                for col in id_columns:
                    result_row[col] = id_group[col]
            result_rows.append(result_row)

    if not result_rows:
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=id_columns,
            index_column=time_col,
            value_column="vaso_ind",
        )

    result_df = pd.DataFrame(result_rows)
    result_cols = list(id_columns) + [time_col, "vaso_ind"] if id_columns else [time_col, "vaso_ind"]
    result_df = result_df[result_cols].reset_index(drop=True)

    return _as_icutbl(result_df, id_columns=id_columns, index_column=time_col, value_column="vaso_ind")

def _infection_empty_result(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
    *,
    reason_code: ConceptEvaluationReason,
    evaluation_status: ConceptEvaluationStatus,
    source: Optional[ConceptAvailabilityRecord] = None,
) -> ICUTable:
    """An empty event set with an explicit evaluated/unavailable disposition."""
    reference = next(iter(tables.values()), None)
    ids = _get_id_columns(reference) if reference is not None else ["stay_id"]
    index = "charttime"
    frame = pd.DataFrame({column: pd.Series(dtype="int64") for column in ids})
    frame[index] = pd.Series(dtype="float64")
    frame[ctx.concept_name] = pd.Series(dtype="boolean")
    result = _as_icutbl(frame, id_columns=ids, index_column=index, value_column=ctx.concept_name)
    set_table_availability(result, ConceptAvailabilityRecord(
        concept=ctx.concept_name,
        database=_callback_source_name(ctx.data_source),
        reason="data_missing" if evaluation_status == "evaluated" else "source_unavailable",
        n_rows=0,
        sources_defined=source.sources_defined if source else (),
        missing_tables=source.missing_tables if source else (),
        reason_code=reason_code,
        evaluation_status=evaluation_status,
    ))
    return result


def _incomplete_component(
    tables: Dict[str, ICUTable], components: Iterable[str],
) -> Optional[ConceptAvailabilityRecord]:
    """The first required component whose own receipt is not complete.

    Blocked, table-missing or not-evaluable inputs cannot support "no
    qualifying event": an empty result over them is not evaluable.
    """
    for name in components:
        record = table_availability(tables.get(name), name)
        if record is not None and (
            record.status == "blocked"
            or record.missing_tables
            or record.evaluation_status == "not_evaluable"
        ):
            return record
    return None


def _not_evaluable_from(
    record: ConceptAvailabilityRecord, tables: Dict[str, ICUTable], ctx: ConceptCallbackContext,
) -> ICUTable:
    reason_code = record.reason_code if record.evaluation_status == "not_evaluable" else None
    return _infection_empty_result(
        tables, ctx,
        reason_code=reason_code or (
            "required_source_table_missing" if record.missing_tables
            else "required_component_missing"
        ),
        evaluation_status="not_evaluable",
        source=record,
    )


def _evaluated_empty_result(
    tables: Dict[str, ICUTable], ctx: ConceptCallbackContext, components: Iterable[str],
) -> ICUTable:
    """An empty event set: evaluated only when every required input is complete."""
    components = tuple(components)
    if any(name not in tables for name in components):
        # A required input that was never loaded cannot support "no event"
        # (delta11r NB-COMPONENT-ABSENT).
        return _infection_empty_result(
            tables, ctx, reason_code="required_component_missing",
            evaluation_status="not_evaluable",
        )
    incomplete = _incomplete_component(tables, components)
    if incomplete is not None:
        return _not_evaluable_from(incomplete, tables, ctx)
    # The same table list as _with_evaluated_empty_receipt: one receipt for
    # every empty event set, whichever path produced it.
    return _infection_empty_result(
        tables, ctx, reason_code="no_qualifying_events_observed",
        evaluation_status="evaluated", source=table_availability(tables.get("abx"), "abx"),
    )


def _with_evaluated_empty_receipt(
    table: ICUTable,
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
    components: Iterable[str],
) -> ICUTable:
    """Give an empty event set from complete sources its one receipt.

    Whether a stay set holds no qualifying event is a property of those stays,
    so the receipt cannot name why *this* batch is empty (no antibiotics, no
    suspected infection, no SOFA rise): a batch-wise reason made the published
    status depend on which stays shared the last batch (2026-11-06 ruling).
    Structural gaps keep their own source-level receipts: an empty result
    over a blocked, table-missing or not-evaluable required input is not
    evaluable (delta9r B-SEPSIS-SCORE-RECEIPT).
    """
    if table.data.empty and table_availability(table, ctx.concept_name) is None:
        incomplete = _incomplete_component(tables, components)
        if incomplete is not None:
            return _not_evaluable_from(incomplete, tables, ctx)
        source = table_availability(tables.get("abx"), "abx")
        set_table_availability(table, ConceptAvailabilityRecord(
            concept=ctx.concept_name,
            database=_callback_source_name(ctx.data_source),
            reason="data_missing",
            n_rows=0,
            sources_defined=source.sources_defined if source else (),
            reason_code="no_qualifying_events_observed",
            evaluation_status="evaluated",
        ))
    return table


def _sepsis_infection_disposition(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
    components: Iterable[str],
) -> Optional[ICUTable]:
    """Inherit the suspected-infection receipt of an empty susp_inf.

    A not-evaluable susp_inf passes through unchanged.  An evaluated one ("no
    qualifying event") is inherited only when every other required component
    is complete: an empty SOFA over a missing source table is not a searched
    negative (delta10r).
    """
    record = table_availability(tables.get("susp_inf"), "susp_inf")
    if record is None or record.evaluation_status is None:
        return None
    if record.evaluation_status == "not_evaluable":
        return _infection_empty_result(
            tables, ctx, reason_code=record.reason_code,
            evaluation_status="not_evaluable", source=record,
        )
    return _evaluated_empty_result(tables, ctx, components)


def _sepsis_definition_input(
    tables: Dict[str, ICUTable], ctx: ConceptCallbackContext, name: str, purpose: str,
) -> ICUTable:
    """A concept a declared sepsis option needs beyond the dictionary inputs.

    Taken from ``tables`` when the caller supplied it, else loaded for the
    same stays.  A failed load raises: the option cannot silently fall back
    to the canonical definition.
    """
    table = tables.get(name)
    if table is None:
        if ctx is None or ctx.resolver is None or ctx.data_source is None:
            raise ValueError(f"{purpose} needs the '{name}' concept, but no resolver is available")
        try:
            loaded = ctx.resolver.load_concepts(
                [name], ctx.data_source, merge=False, patient_ids=ctx.patient_ids,
                verbose=False, interval=ctx.interval, r_compatible=False,
            )
        except TYPED_VALUE_FAILURES:
            raise  # a typed failure keeps its type (D10D)
        except Exception as exc:
            raise RuntimeError(
                f"sepsis_definition_input_load_failed: {name} for {purpose} "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        table = loaded.get(name) if isinstance(loaded, dict) else loaded
    if not isinstance(table, ICUTable):
        raise ValueError(f"{purpose} needs the '{name}' concept, which did not load")
    return table


def _sep3_icu_bounds(
    tables: Dict[str, ICUTable], ctx: ConceptCallbackContext,
    id_columns: List[str], sofa: pd.DataFrame, susp: pd.DataFrame, index_column: str,
) -> pd.DataFrame:
    """Per-stay [ICU admission, ICU discharge] hours for ``onset_scope="icu"``."""
    for frame in (sofa, susp):
        if index_column in frame.columns and not pd.api.types.is_numeric_dtype(frame[index_column]):
            raise ValueError(
                "onset_scope='icu' needs a time index in hours since ICU admission "
                "(align_to_admission=True)"
            )
    los = _sepsis_definition_input(tables, ctx, "los_icu", "onset_scope='icu'")
    los_ids = list(los.id_columns or [])
    if [c.lower() for c in los_ids] != [c.lower() for c in id_columns]:
        raise ValueError(
            f"onset_scope='icu': los_icu is keyed by {los_ids}, sep3 by {list(id_columns)}"
        )
    frame = los.data.rename(columns=dict(zip(los_ids, id_columns)))
    bounds = _sep3_declared.icu_stay_bounds(frame, id_columns, los.value_column or "los_icu")
    candidates = pd.concat([sofa[id_columns], susp[id_columns]]).drop_duplicates()
    unbounded = len(candidates.merge(bounds[id_columns], on=id_columns, how="left", indicator=True)
                    .query("_merge == 'left_only'"))
    if unbounded:
        logger.warning(
            "sep3 onset_scope='icu': %d stay(s) without an ICU length of stay; "
            "none of their onsets is counted", unbounded,
        )
    return bounds


def _callback_sep3(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Sepsis-3 onset (ricu ``sep3``) with declared definition options.

    ``ctx.kwargs`` (validated before any data is touched):

    - ``si_window`` ("first" | "last" | "any", default "first"): which
      suspected-infection (SI) event(s) open a window.
    - ``delta_fun`` / ``delta_function`` (default ``delta_cummin``): how the
      baseline SOFA inside the window is chosen.
    - ``sofa_thresh`` / ``delta_sofa`` (default 2), ``si_lwr`` (48 h) and
      ``si_upr`` (24 h): SOFA criterion over [SI - si_lwr, SI + si_upr].
    - ``baseline_sofa`` ("window" | "zero", default "window"): "zero" takes
      the baseline SOFA as 0, so the criterion is absolute SOFA >=
      ``sofa_thresh`` in the window (mimic-code ``sepsis3.sql``); it cannot be
      combined with an explicit ``delta_fun``.
    - ``onset_scope`` ("all" | "icu", default "all"): "icu" counts only SI
      events and SOFA onsets inside [ICU admission, ICU discharge] (hours
      since ICU admission; discharge from the ``los_icu`` concept).  A stay
      without an ICU length of stay has no onset in scope.
    - ``keep_components`` (default False).

    Defaults reproduce the canonical ricu definition unchanged.
    """
    kwargs = ctx.kwargs if ctx and ctx.kwargs else {}
    baseline_sofa = _sep3_declared.declared_choice(
        "baseline_sofa", kwargs.get("baseline_sofa"), _sep3_declared.BASELINE_SOFA_CHOICES
    )
    onset_scope = _sep3_declared.declared_choice(
        "onset_scope", kwargs.get("onset_scope"), _sep3_declared.ONSET_SCOPE_CHOICES
    )
    explicit_delta = kwargs.get("delta_fun", kwargs.get("delta_function"))
    if baseline_sofa == "zero" and explicit_delta is not None:
        raise ValueError(
            "baseline_sofa='zero' fixes the SOFA baseline at 0; it cannot be combined "
            f"with delta_fun={explicit_delta!r}"
        )
    disposition = _sepsis_infection_disposition(tables, ctx, ("sofa", "susp_inf"))
    if disposition is not None:
        return disposition
    # Check if required tables exist
    if "sofa" not in tables or "susp_inf" not in tables:
        return _infection_empty_result(
            tables, ctx, reason_code="required_component_missing",
            evaluation_status="not_evaluable",
        )
    
    # Convert ID columns if needed (hadm_id → stay_id) before merging
    # This replicates R ricu's automatic ID conversion in collect_dots()
    id_columns, index_column, converted_tables = _assert_shared_schema(
        {"sofa": tables["sofa"], "susp_inf": tables["susp_inf"]},
        ctx=ctx,
        convert_ids=True
    )
    
    # Both components were loaded; one the schema step removed was empty.
    # No rows in these stays is data, not a missing component.
    if "sofa" not in converted_tables or "susp_inf" not in converted_tables:
        return _evaluated_empty_result(tables, ctx, ("sofa", "susp_inf"))
    
    # Use converted tables
    sofa_tbl = converted_tables["sofa"]
    susp_tbl = converted_tables["susp_inf"]
    
    # Standardize time column names - both need to use the same column name
    sofa_data = sofa_tbl.data.copy()
    susp_data = susp_tbl.data.copy()
    
    # Rename time columns to index_column if they differ
    if sofa_tbl.index_column and sofa_tbl.index_column != index_column and sofa_tbl.index_column in sofa_data.columns:
        sofa_data = sofa_data.rename(columns={sofa_tbl.index_column: index_column})
    if susp_tbl.index_column and susp_tbl.index_column != index_column and susp_tbl.index_column in susp_data.columns:
        susp_data = susp_data.rename(columns={susp_tbl.index_column: index_column})

    sep3_index = coalesce(sofa_tbl.index_column, susp_tbl.index_column, index_column)
    declared = {}
    if onset_scope == "icu":
        declared["onset_bounds"] = _sep3_icu_bounds(
            tables, ctx, list(id_columns), sofa_data, susp_data, sep3_index,
        )
    result = sep3_detector(
        sofa=sofa_data,
        susp_inf=susp_data,
        id_cols=list(id_columns),
        index_col=sep3_index,
        si_window=str(kwargs.get("si_window", "first")),
        delta_fun=(
            _sep3_declared.delta_zero_baseline if baseline_sofa == "zero"
            else _sepsis_delta_fun(explicit_delta)
        ),
        sofa_thresh=_callback_int(
            kwargs.get("sofa_thresh", kwargs.get("delta_sofa")), 2
        ),
        si_lwr=_callback_timedelta(kwargs.get("si_lwr"), 48),
        si_upr=_callback_timedelta(kwargs.get("si_upr"), 24),
        keep_components=_callback_bool(kwargs.get("keep_components"), False),
        **declared,
    )

    return _with_evaluated_empty_receipt(
        _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column="sep3"),
        tables, ctx, ("sofa", "susp_inf"),
    )

def _callback_sep3_sofa2(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    sofa2_kwargs = ctx.kwargs if ctx and ctx.kwargs else {}
    for option, choices in (
        ("baseline_sofa", _sep3_declared.BASELINE_SOFA_CHOICES),
        ("onset_scope", _sep3_declared.ONSET_SCOPE_CHOICES),
    ):
        if _sep3_declared.declared_choice(option, sofa2_kwargs.get(option), choices) != choices[0]:
            raise ValueError(f"{option} is declared for sep3 only, not sep3_sofa2")
    disposition = _sepsis_infection_disposition(tables, ctx, ("sofa2", "susp_inf"))
    if disposition is not None:
        return disposition
    if "sofa2" not in tables or "susp_inf" not in tables:
        return _infection_empty_result(
            tables, ctx, reason_code="required_component_missing",
            evaluation_status="not_evaluable",
        )

    id_columns, index_column, converted_tables = _assert_shared_schema(
        {"sofa2": tables["sofa2"], "susp_inf": tables["susp_inf"]},
        ctx=ctx,
        convert_ids=True
    )

    if "sofa2" not in converted_tables or "susp_inf" not in converted_tables:
        # Both loaded; a component removed as empty is data, not a gap, unless
        # its own receipt says the source is incomplete.
        return _evaluated_empty_result(tables, ctx, ("sofa2", "susp_inf"))

    sofa2_tbl = converted_tables["sofa2"]
    susp_tbl = converted_tables["susp_inf"]

    sofa2_data = sofa2_tbl.data.copy()
    susp_data = susp_tbl.data.copy()

    # The SOFA-2 concept leaves a gap-filled hour without any owner row
    # unscored (NA), but the published sofa2_score total normal-imputes it to
    # 0, as ricu's sofa_score does (fill_gaps, slide, rowSums(na.rm = TRUE))
    # before sep3 takes delta_cummin over [SI - 48 h, SI + 24 h].  The
    # streamed export derives sep3_sofa2 from that published total; use the
    # same values here so the onset does not depend on the execution path.
    # A database without structural SOFA-2 support keeps an all-NA total.
    sofa2_database = getattr(getattr(ctx.data_source, "config", None), "name", "") if ctx else ""
    if "sofa2" in sofa2_data.columns:
        sofa2_data["sofa2"] = sofa2_total_for_sepsis_delta(
            sofa2_data["sofa2"], sofa2_database
        ).to_numpy()

    if sofa2_tbl.index_column and sofa2_tbl.index_column != index_column and sofa2_tbl.index_column in sofa2_data.columns:
        sofa2_data = sofa2_data.rename(columns={sofa2_tbl.index_column: index_column})
    if susp_tbl.index_column and susp_tbl.index_column != index_column and susp_tbl.index_column in susp_data.columns:
        susp_data = susp_data.rename(columns={susp_tbl.index_column: index_column})

    kwargs = ctx.kwargs if ctx and ctx.kwargs else {}
    result = sep3_sofa2_detector(
        sofa2=sofa2_data,
        susp_inf_df=susp_data,
        id_cols=list(id_columns),
        index_col=coalesce(sofa2_tbl.index_column, susp_tbl.index_column, index_column),
        si_window=str(kwargs.get("si_window", "first")),
        delta_fun=_sepsis_delta_fun(
            kwargs.get("delta_fun", kwargs.get("delta_function"))
        ),
        sofa_thresh=_callback_int(
            kwargs.get("sofa_thresh", kwargs.get("delta_sofa")), 2
        ),
        si_lwr=_callback_timedelta(kwargs.get("si_lwr"), 48),
        si_upr=_callback_timedelta(kwargs.get("si_upr"), 24),
        keep_components=_callback_bool(kwargs.get("keep_components"), False),
    )

    return _with_evaluated_empty_receipt(
        _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column="sep3_sofa2"),
        tables, ctx, ("sofa2", "susp_inf"),
    )

def _callback_vaso60(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    rate_names = [name for name in tables if name.endswith("_rate")]
    dur_names = [name for name in tables if name.endswith("_dur")]
    if not rate_names or not dur_names:
        raise ValueError("vaso60 requires both rate and duration concepts.")

    rate_name = rate_names[0]
    dur_name = dur_names[0]

    rate_tbl = tables[rate_name]
    dur_tbl = tables[dur_name]
    
    # Handle empty input data
    if rate_tbl.data.empty or dur_tbl.data.empty:
        # Return empty result with proper schema
        id_cols = rate_tbl.id_columns or dur_tbl.id_columns or ['stay_id']
        idx_col = rate_tbl.index_column or dur_tbl.index_column or 'charttime'
        return _as_icutbl(
            pd.DataFrame(columns=list(id_cols) + [idx_col, ctx.concept_name]),
            id_columns=id_cols,
            index_column=idx_col,
            value_column=ctx.concept_name,
        )

    id_columns, index_column, _ = _assert_shared_schema({rate_name: rate_tbl, dur_name: dur_tbl})

    def _reload_component_with_identifiers(
        name: str,
        table: ICUTable,
    ) -> ICUTable:
        """Recover a cache-corrupted component without crossing patient rows.

        Nested SOFA loads can encounter a stale aggregate-cache entry whose
        identifier metadata is intact even though the physical ID column was
        projected away.  Joining that frame to duration windows would either
        fail with an opaque ``KeyError`` or, worse, require a cross-patient
        fallback.  Bypass the concept cache once and require the reloaded
        component to satisfy its declared identifier contract.
        """

        missing = [column for column in id_columns if column not in table.data.columns]
        if not missing:
            return table
        if ctx is None or ctx.resolver is None or ctx.data_source is None:
            raise ValueError(
                f"vaso60 component '{name}' is missing identifier columns {missing}"
            )

        loaded = ctx.resolver.load_concepts(
            [name],
            ctx.data_source,
            merge=False,
            aggregate=False,
            patient_ids=ctx.patient_ids,
            verbose=False,
            interval=ctx.interval,
            align_to_admission=True,
            r_compatible=False,
            concept_workers=1,
            _skip_concept_cache=True,
            _allow_missing_concept=True,
        )
        refreshed = loaded.get(name) if isinstance(loaded, dict) else loaded
        if not isinstance(refreshed, ICUTable):
            raise ValueError(
                f"vaso60 component '{name}' could not be reloaded with identifiers"
            )
        still_missing = [
            column for column in id_columns if column not in refreshed.data.columns
        ]
        if still_missing:
            raise ValueError(
                f"vaso60 component '{name}' is missing identifier columns "
                f"{still_missing} after an uncached reload"
            )
        return refreshed

    rate_tbl = _reload_component_with_identifiers(rate_name, rate_tbl)
    dur_tbl = _reload_component_with_identifiers(dur_name, dur_tbl)
    if index_column is None:
        raise ValueError("vaso60 requires time-indexed component tables.")

    final_interval = ctx.interval
    if isinstance(final_interval, str):
        final_interval = pd.to_timedelta(final_interval)
    elif final_interval is not None and not isinstance(final_interval, pd.Timedelta):
        final_interval = pd.to_timedelta(final_interval)

    if final_interval is None:
        final_interval = _infer_interval_from_table(rate_tbl)

    rate_df = rate_tbl.data.copy()
    dur_df = dur_tbl.data.copy()
    rate_col = rate_tbl.value_column or rate_name
    dur_col = dur_tbl.value_column or dur_name
    
    # 修复：确保index_column在两个DataFrame中都存在
    # change_interval可能将列名改为'start',需要使用实际的列名
    rate_index_col = index_column if index_column in rate_df.columns else (rate_tbl.index_column if rate_tbl.index_column and rate_tbl.index_column in rate_df.columns else None)
    dur_index_col = index_column if index_column in dur_df.columns else (dur_tbl.index_column if dur_tbl.index_column and dur_tbl.index_column in dur_df.columns else None)
    
    if rate_index_col is None or dur_index_col is None:
        # 尝试查找时间列
        rate_time_cols = [c for c in rate_df.columns if c in ['start', 'measuredat', 'charttime', index_column]]
        dur_time_cols = [c for c in dur_df.columns if c in ['start', 'measuredat', 'charttime', index_column]]
        if rate_time_cols and dur_time_cols:
            rate_index_col = rate_time_cols[0]
            dur_index_col = dur_time_cols[0]
        else:
            raise ValueError(f"vaso60: time column not found. Expected '{index_column}' but rate has {list(rate_df.columns[:5])}, dur has {list(dur_df.columns[:5])}")

    # Identify unit column heuristically if metadata is missing
    rate_unit_col = rate_tbl.unit_column
    if (rate_unit_col is None or rate_unit_col not in rate_df.columns) and not rate_df.empty:
        for candidate in rate_df.columns:
            # 🔧 FIX 2025-01: More precise unit column matching
            # Avoid matching ID columns like 'patientunitstayid' which contain 'unit'
            # Only match columns that look like unit columns: 'unit', 'rate_unit', 'drugunit' etc.
            candidate_lower = candidate.lower()
            if candidate_lower in id_columns:
                continue  # Skip ID columns
            # Match 'unit' as a word boundary, not just substring
            if candidate_lower == 'unit' or candidate_lower.endswith('_unit') or candidate_lower.startswith('unit_') or 'rateunit' in candidate_lower or 'drugunit' in candidate_lower:
                rate_unit_col = candidate
                break

    # Normalise unit strings to canonical tokens to simplify conversion logic
    def _normalise_unit(value: object) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        token = str(value).strip().lower()
        if not token:
            return ""
        replacements = (
            ("μ", "u"),
            ("µ", "u"),
            ("mcg", "ug"),
            (" per ", "/"),
            ("per", "/"),
            (" minutes", " min"),
            (" minute", " min"),
            ("mins", "min"),
            ("min.", "min"),
            (" hours", " h"),
            (" hour", " h"),
            ("hrs", "h"),
            ("hr", "h"),
            ("mg/hr", "mg/h"),
            ("kgmin", "kg/min"),
            ("ugkgmin", "ug/kg/min"),
        )
        for old, new in replacements:
            token = token.replace(old, new)
        while "//" in token:
            token = token.replace("//", "/")
        return token

    unit_tokens: Optional[pd.Series]
    if rate_unit_col and rate_unit_col in rate_df.columns:
        unit_tokens = rate_df[rate_unit_col].map(_normalise_unit)
    else:
        unit_tokens = None

    if unit_tokens is not None:
        rate_df["__unit_token"] = unit_tokens

    # 统一时间列：若任一为数值型（相对小时），将双方都转换为基于同一锚点的datetime
    base_time = pd.Timestamp('2000-01-01')
    ds_name = ''
    if ctx is not None:
        ds_cfg = getattr(getattr(ctx, 'data_source', None), 'config', None)
        ds_name = getattr(ds_cfg, 'name', '') if ds_cfg is not None else ''
    
    # 🔧 FIX 2025-01: Database-specific time units
    # After sic_dur/sic_rate_kg callbacks, SIC medication Offset is already converted to hours
    # All databases use hours for relative time at this point
    numeric_unit = 'h'  # All databases: hours (SIC medication Offset already converted from seconds)

    rate_time_is_numeric = pd.api.types.is_numeric_dtype(rate_df[rate_index_col])
    dur_time_is_numeric = pd.api.types.is_numeric_dtype(dur_df[dur_index_col])
    
    if rate_time_is_numeric or dur_time_is_numeric:
        if rate_time_is_numeric:
            rate_df[rate_index_col] = base_time + pd.to_timedelta(pd.to_numeric(rate_df[rate_index_col], errors='coerce'), unit=numeric_unit)
        else:
            rate_df[rate_index_col] = pd.to_datetime(rate_df[rate_index_col], errors='coerce')
        if dur_time_is_numeric:
            dur_df[dur_index_col] = base_time + pd.to_timedelta(pd.to_numeric(dur_df[dur_index_col], errors='coerce'), unit=numeric_unit)
        else:
            dur_df[dur_index_col] = pd.to_datetime(dur_df[dur_index_col], errors='coerce')
    else:
        # 双方原本均为datetime，标准化为tz-naive
        rate_df[rate_index_col] = pd.to_datetime(rate_df[rate_index_col], errors='coerce')
        dur_df[dur_index_col] = pd.to_datetime(dur_df[dur_index_col], errors='coerce')

    # 🔧 FIX for ricu compatibility (confirmed from R source callback-cncpt.R, callback-itm.R):
    # R ricu pipeline: hirid_rate_kg → expand_intervals(LOCF per infusion) → MEDIAN per
    # (patient, minute) → vaso60 [non-equi join, change_interval(1h), aggregate("max")].
    # expand_intervals = create_intervals(overhang=1h, max_len=6h) + expand(step=1min)
    # Since EasyICU loads sub-concepts with aggregate=False, we replicate this here.
    rate_df[rate_index_col] = rate_df[rate_index_col].dt.floor('min')

    # Detect infusion group column for per-infusion LOCF
    _infusion_col = None
    for _candidate in ['infusionid', 'orderid', 'linkorderid']:
        if _candidate in rate_df.columns:
            _infusion_col = _candidate
            break

    # Only a row with an infusion id is an infusion.  The column itself can be
    # present and entirely NA: MIMIC-III's MetaVision rate source keeps
    # linkorderid only while it has no rows, so a patient batch without
    # MetaVision epinephrine carried an all-NA linkorderid and its CareVue
    # rows were LOCF-expanded as one null-id infusion, while the same stays in
    # a larger batch were not (lead-r13: epi60 in 16 of 3,000 sample stays,
    # SOFA cardio in 2).  Deciding per row keeps every stay independent of
    # the others in its batch.
    _plain_rate_rows = None
    if _infusion_col is not None:
        _has_infusion = rate_df[_infusion_col].notna()
        _plain_rate_rows = rate_df.loc[~_has_infusion].drop(columns=[_infusion_col])
        rate_df = rate_df.loc[_has_infusion]
        if rate_df.empty:
            rate_df, _plain_rate_rows, _infusion_col = _plain_rate_rows, None, None

    if _infusion_col is not None and len(rate_df) > 0:
        # Vectorized per-infusion LOCF expansion at minute level
        # (R ricu create_intervals overhang=1h, max_len=6h + expand step=1min)
        _overhang_min = 60
        _max_len_min = 360
        _step = pd.Timedelta(minutes=1)
        _group_cols = id_columns + [_infusion_col]
        rate_df = rate_df.sort_values(_group_cols + [rate_index_col]).reset_index(drop=True)
        # next_time per group
        _next_time = rate_df.groupby(_group_cols, dropna=False)[rate_index_col].shift(-1)
        _gap_min = (_next_time - rate_df[rate_index_col]).dt.total_seconds() / 60.0
        # For last row in group: overhang; otherwise min(gap-1, max_len-1, overhang-1)
        _dur_min = np.where(
            _gap_min.isna(),
            _overhang_min - 1,
            np.minimum.reduce([
                _gap_min.fillna(0).values - 1,
                np.full(len(rate_df), _max_len_min - 1, dtype=float),
                np.full(len(rate_df), _overhang_min - 1, dtype=float),
            ]),
        )
        _dur_min = np.maximum(_dur_min, 0).astype(np.int64)
        _repeat = (_dur_min + 1).astype(np.int64)  # minutes per row (inclusive)
        _total = int(_repeat.sum())
        if _total > 0:
            # Fully vectorized repeat + per-row 0..k-1 offsets
            _idx_repeat = np.repeat(np.arange(len(rate_df)), _repeat)
            # offsets = position within each repeat group (0, 1, ..., _repeat[i]-1)
            _group_start = np.repeat(np.cumsum(_repeat) - _repeat, _repeat)
            _offsets = np.arange(_total) - _group_start
            _expanded = rate_df.iloc[_idx_repeat].reset_index(drop=True)
            _expanded[rate_index_col] = _expanded[rate_index_col] + pd.to_timedelta(_offsets, unit='m')
            rate_df = _expanded
        # Drop infusion column — R ricu expand drops grp_var
        if _infusion_col in rate_df.columns:
            rate_df = rate_df.drop(columns=[_infusion_col])

        # MEDIAN per (patient, minute) — ONLY when LOCF was applied.
        # For LOCF-expanded data, multiple values at same minute = concurrent
        # overlapping infusions → MEDIAN gives the "typical" rate (R ricu behavior).
        # For non-LOCF DBs (SIC/MIMIC/etc.), multiple values at same time represent
        # sequential rate changes → keep them and let final MAX aggregation pick.
        rate_df = (
            rate_df.groupby(id_columns + [rate_index_col], dropna=False)[rate_col]
            .median()
            .reset_index()
        )
    if _plain_rate_rows is not None and not _plain_rate_rows.empty:
        rate_df = pd.concat([rate_df, _plain_rate_rows], ignore_index=True, sort=False)
    # Duration starts are exact episode boundaries; minute flooring would
    # shift the end backwards and lose a final partial hour (R6-F015).
    dur_df['__dur_time_min'] = dur_df[dur_index_col]

    durations = dur_df[dur_col]
    if pd.api.types.is_timedelta64_dtype(durations):
        pass
    elif pd.api.types.is_datetime64_any_dtype(durations):
        # Duration column is datetime type (probably a bug from calc_dur)
        # This shouldn't happen, but if it does, try to detect if it's actually timedelta stored as datetime
        # For now, skip conversion and let it fail gracefully
        logger.warning(f"{dur_col} has datetime dtype instead of timedelta, attempting conversion...")
        # Just set durations to NaN to avoid crash
        durations = pd.Series([pd.NaT] * len(durations), index=durations.index, dtype='timedelta64[ns]')
    else:
        # Duration is numeric (hours) - this is the common case for MIMIC-IV and most databases
        # Convert numeric durations to timedelta
        # IMPORTANT: pd.to_timedelta() without unit treats numbers as NANOSECONDS, not hours!
        # We need to explicitly specify the unit based on the database
        numeric_durations = pd.to_numeric(durations, errors="coerce")
        # Every *_dur callback returns hours. The unit is never inferred from
        # the magnitude: one 8,784 h eICU order span used to switch a whole
        # cohort's durations to minutes (2026-11-04 audit round 3, R3-04).
        durations = pd.to_timedelta(numeric_durations, unit="h", errors="coerce")

    dur_df["__duration"] = durations
    dur_df = dur_df.dropna(subset=["__duration", dur_index_col])
    dur_df = dur_df[dur_df["__duration"] > pd.Timedelta(0)]

    if dur_df.empty or rate_df.empty:
        # 使用rate_index_col作为最终输出的时间列（因为它更可能是标准列名）
        output_index_col = rate_index_col if rate_index_col in ['start', 'measuredat', 'charttime'] else dur_index_col
        cols = id_columns + [output_index_col, ctx.concept_name]
        return _as_icutbl(
            pd.DataFrame(columns=cols),
            id_columns=id_columns,
            index_column=output_index_col,
            value_column=ctx.concept_name,
        )

    # R ricu vaso60: start at minute precision, end = start + duration
    dur_df["__start"] = dur_df[dur_index_col]
    dur_df["__end"] = dur_df[dur_index_col] + dur_df["__duration"]

    # ricu's vaso60 merges episodes no further apart than max_gap (5 min by
    # default); a caller's max_gap was ignored (2026-11-04 audit round 4, R4-105).
    max_gap = pd.Timedelta(ctx.kwargs.get("max_gap", pd.Timedelta(minutes=5)))

    # Filter id_columns to only include columns that actually exist in dur_df
    # This handles cases where ID columns were filtered out during processing (e.
    existing_id_cols = [col for col in id_columns if col in dur_df.columns]
    if len(existing_id_cols) != len(id_columns):
        missing_cols = set(id_columns) - set(existing_id_cols)
        import logging
        logging.debug(f"_callback_vaso60: Missing ID columns {missing_cols} in duration dataframe. Using available columns: {existing_id_cols}")

    # If no valid ID columns exist, create a dummy one for processing
    if not existing_id_cols:
        dur_df["__dummy_id"] = 1
        existing_id_cols = ["__dummy_id"]
        import logging
        logging.debug("_callback_vaso60: No valid ID columns found. Using dummy ID column.")

    intervals = _merge_intervals(
        dur_df[existing_id_cols + ["__start", "__end"]],
        id_columns=existing_id_cols,
        start_col="__start",
        end_col="__end",
        max_gap=max_gap,
    )

    if intervals.empty:
        output_index_col = rate_index_col if rate_index_col in ['start', 'measuredat', 'charttime'] else dur_index_col
        cols = id_columns + [output_index_col, ctx.concept_name]
        return _as_icutbl(
            pd.DataFrame(columns=cols),
            id_columns=id_columns,
            index_column=output_index_col,
            value_column=ctx.concept_name,
        )

    intervals["__length"] = intervals["__end"] - intervals["__start"]
    intervals = intervals[intervals["__length"] >= pd.Timedelta(hours=1)].copy()

    if intervals.empty:
        output_index_col = rate_index_col if rate_index_col in ['start', 'measuredat', 'charttime'] else dur_index_col
        cols = id_columns + [output_index_col, ctx.concept_name]
        return _as_icutbl(
            pd.DataFrame(columns=cols),
            id_columns=id_columns,
            index_column=output_index_col,
            value_column=ctx.concept_name,
        )

    rate_df = rate_df.dropna(subset=[rate_index_col])
    rate_df[rate_col] = pd.to_numeric(rate_df[rate_col], errors="coerce")

    if rate_unit_col and "__unit_token" in rate_df.columns and not rate_df.empty:
        unit_tokens = rate_df["__unit_token"]

        standard_units = {"ug/kg/min", "mcg/kg/min"}
        needs_conversion_mask = unit_tokens.notna() & ~unit_tokens.isin(standard_units)

        if needs_conversion_mask.any():
            units_requiring_weight = {"ug/min", "mcg/min", "mg/h", "mg/hr"}
            simple_conversions = {"mg/kg/h", "mg/kg/hr"}

            weight_merge_col = None
            if unit_tokens.isin(units_requiring_weight).any():
                weight_concept = ctx.kwargs.get("weight_concept", "weight")
                weight_table = ctx.kwargs.get("weight_table")
                if weight_table is None:
                    try:
                        loaded = ctx.resolver.load_concepts(
                            [weight_concept],
                            ctx.data_source,
                            merge=True,
                            aggregate="last",
                            patient_ids=ctx.patient_ids,
                            verbose=False,
                            align_to_admission=False,
                        )
                        if isinstance(loaded, dict):
                            weight_table = loaded.get(weight_concept)
                        else:
                            weight_table = loaded
                    except TYPED_VALUE_FAILURES:
                        raise  # a typed failure keeps its type (D10D)
                    except Exception as exc:
                        # A failed weight load is not a stay without weight:
                        # every per-minute rate in the batch would become NA.
                        raise RuntimeError(
                            f"vasopressor_weight_load_failed: {weight_concept} "
                            f"({type(exc).__name__}: {exc})"
                        ) from exc

                if isinstance(weight_table, ICUTable):
                    weight_df = weight_table.data.copy()
                    weight_ids = list(weight_table.id_columns)
                    if weight_ids:
                        value_col = weight_table.value_column or weight_concept
                        if value_col not in weight_df.columns:
                            non_id_cols = [col for col in weight_df.columns if col not in weight_ids]
                            if non_id_cols:
                                value_col = non_id_cols[0]
                        if value_col in weight_df.columns:
                            usable_cols = list(weight_ids) + [value_col]
                            weight_df = weight_df[usable_cols].dropna(subset=[value_col])
                            if weight_table.index_column and weight_table.index_column in weight_df.columns:
                                order_cols = weight_ids + [weight_table.index_column]
                                weight_df = weight_df.sort_values(order_cols)
                            weight_df = weight_df.drop_duplicates(subset=weight_ids, keep="last")
                            merge_df = weight_df.rename(columns={value_col: "__weight_kg"})
                            rate_df = rate_df.merge(merge_df, on=weight_ids, how="left")
                            weight_merge_col = "__weight_kg"

            if unit_tokens.isin(units_requiring_weight).any():
                if weight_merge_col is None or weight_merge_col not in rate_df.columns:
                    missing = unit_tokens[unit_tokens.isin(units_requiring_weight)].unique()
                    raise ValueError(
                        "Unable to convert vasopressor rates without patient weight for units "
                        f"{sorted(map(str, missing))}. "
                        "Ensure a weight concept is available or pass 'weight_table' via ctx.kwargs."
                    )

            for unit in unit_tokens[needs_conversion_mask].unique():
                if not unit:
                    continue
                mask = unit_tokens == unit
                if unit in {"ug/min", "mcg/min"}:
                    weights = rate_df.loc[mask, weight_merge_col]
                    rate_df.loc[mask, rate_col] = convert_vaso_rate(
                        rate_df.loc[mask, rate_col],
                        "ug/min",
                        weight_kg=weights,
                    )
                elif unit in {"mg/h", "mg/hr"}:
                    weights = rate_df.loc[mask, weight_merge_col]
                    source_unit = "mg/h" if unit == "mg/h" else "mg/hr"
                    rate_df.loc[mask, rate_col] = convert_vaso_rate(
                        rate_df.loc[mask, rate_col],
                        source_unit,
                        weight_kg=weights,
                    )
                elif unit in simple_conversions:
                    source_unit = "mg/kg/h" if unit == "mg/kg/h" else "mg/kg/hr"
                    rate_df.loc[mask, rate_col] = convert_vaso_rate(
                        rate_df.loc[mask, rate_col],
                        source_unit,
                    )
                else:
                    print(
                        f"⚠️  Warning: unsupported vasopressor rate unit '{unit}' encountered in {ctx.concept_name}; leaving values unconverted."
                    )
                    continue

                if rate_unit_col in rate_df.columns:
                    rate_df.loc[mask, rate_unit_col] = "ug/kg/min"

            if weight_merge_col and weight_merge_col in rate_df.columns:
                rate_df = rate_df.drop(columns=[weight_merge_col])

    if "__unit_token" in rate_df.columns:
        rate_df = rate_df.drop(columns=["__unit_token"])

    rate_df = rate_df.dropna(subset=[rate_col])

    if rate_df.empty:
        output_index_col = rate_index_col if rate_index_col in ['start', 'measuredat', 'charttime'] else dur_index_col
        cols = id_columns + [output_index_col, ctx.concept_name]
        return _as_icutbl(
            pd.DataFrame(columns=cols),
            id_columns=id_columns,
            index_column=output_index_col,
            value_column=ctx.concept_name,
        )

    # 🔧 FIX: Carry forward rate values by +1 hour for MIMIC CareVue data
    # R ricu's expand_intervals expands rate records at 1-minute resolution.
    # A rate charted at fractional relative hour H (e.g., 30.866h) is expanded
    # for ~59 minutes, spanning into hour H+1. After flooring to hours and
    # taking max, hour H+1 gets the HIGHER of old and new rate.
    # easyicu's expand_intervals uses 1-hour steps, losing this cross-boundary effect.
    # This only affects MIMIC CareVue (mimic_rate_cv → expand_intervals path).
    # Other databases use different callbacks with proper start/stop expansion.
    # A rate runs until the next chart of the stay, at most one hour, so it
    # reaches the next hour only when that coverage crosses the boundary.
    # Copying every row (including a down-titration charted in the same hour
    # and on-the-hour charts) kept the higher previous rate for a whole extra
    # hour (2026-11-04 audit round 4, R4-019).
    if ds_name.lower() in ('mimic', 'mimic_demo'):
        rate_df = rate_df.sort_values(id_columns + [rate_index_col], kind="mergesort")
        next_time = (
            rate_df.groupby(id_columns, dropna=False)[rate_index_col].shift(-1)
            if id_columns else rate_df[rate_index_col].shift(-1)
        )
        reach = rate_df[rate_index_col] + (next_time - rate_df[rate_index_col]).clip(
            upper=pd.Timedelta(hours=1)
        ).fillna(pd.Timedelta(hours=1))
        next_hour = rate_df[rate_index_col].dt.floor("h") + pd.Timedelta(hours=1)
        crosses = (reach > next_hour).fillna(False)
        rate_shifted = rate_df.loc[crosses].copy()
        rate_shifted[rate_index_col] = next_hour[crosses]
        rate_df = pd.concat([rate_df, rate_shifted], ignore_index=True)

    merged = rate_df.merge(intervals.drop(columns=["__length"]), on=id_columns, how="inner")
    # Hourly rate grids (HiRID, AUMC) sit on the floored hour while a duration
    # starts at its exact minute; compare on the same basis so the hour that
    # contains the start keeps its rate (2026-11-04 audit round 3, R3-02).
    window_start = merged["__start"].dt.floor(final_interval or pd.Timedelta(hours=1))
    before_end = merged[rate_index_col] < merged["__end"]
    mask = (merged[rate_index_col] >= window_start) & before_end
    filtered = merged[mask]

    if filtered.empty:
        output_index_col = rate_index_col if rate_index_col in ['start', 'measuredat', 'charttime'] else dur_index_col
        cols = id_columns + [output_index_col, ctx.concept_name]
        return _as_icutbl(
            pd.DataFrame(columns=cols),
            id_columns=id_columns,
            index_column=output_index_col,
            value_column=ctx.concept_name,
        )

    filtered = filtered.drop(columns=["__start", "__end"])
    grouped = (
        filtered.groupby(id_columns + [rate_index_col], dropna=False)[rate_col]
        .max()
        .reset_index()
    )
    grouped[ctx.concept_name] = grouped[rate_col]
    grouped = grouped.drop(columns=[rate_col])

    if final_interval is not None and not grouped.empty:
        # 🔧 R ricu's vaso60: change_interval(res, final_int) then aggregate(res, "max")
        # = floor to hours + MAX per (patient, hour). No LOCF, no MEDIAN.
        grouped[rate_index_col] = grouped[rate_index_col].dt.floor(final_interval)
        grouped = (
            grouped.groupby(id_columns + [rate_index_col], dropna=False)[ctx.concept_name]
            .max()
            .reset_index()
        )

    output_index_col = rate_index_col if rate_index_col in ['start', 'measuredat', 'charttime'] else dur_index_col
    cols = id_columns + [output_index_col, ctx.concept_name]
    avail_cols = [c for c in cols if c in grouped.columns]
    result = grouped[avail_cols].reset_index(drop=True)
    # 若上面为了计算将时间转换为datetime（源头为相对小时），在返回前还原为相对小时
    if rate_time_is_numeric or dur_time_is_numeric:
        try:
            result[output_index_col] = (pd.to_datetime(result[output_index_col], errors='coerce') - base_time) / pd.Timedelta(hours=1)
        except Exception:
            logger.debug(
                "Failed to restore callback time column %s",
                output_index_col,
                exc_info=True,
            )
    return _as_icutbl(
        result,
        id_columns=id_columns,
        index_column=output_index_col,
        value_column=ctx.concept_name,
    )

def _susp_inf_death_times(
    tables: Dict[str, ICUTable], ctx: ConceptCallbackContext,
    abx_tbl: ICUTable, index_column: str,
) -> Optional[pd.DataFrame]:
    """Death times on the antibiotic axis, for the ``abx_min_days`` window end.

    The time is the ``death`` concept's index, or its ``death_time`` companion
    (hours from ICU admission; per-source meaning in
    ``utils.death_time_semantics``).  A death without a time ends no window.
    """
    from ..utils.death_time_semantics import DEATH_TIME_COMPANION

    death = _sepsis_definition_input(tables, ctx, "death", "abx_min_days")
    if death.data.empty:
        return None
    ids, _, converted = _assert_shared_schema(
        {"abx": abx_tbl, "death": death}, ctx=ctx, convert_ids=True
    )
    if "death" not in converted:
        return None
    if list(ids) != list(abx_tbl.id_columns):
        raise ValueError(f"abx_min_days: death is keyed by {list(ids)}, abx by {list(abx_tbl.id_columns)}")
    table = converted["death"]
    data = table.data
    time_col = next(
        (c for c in (table.index_column, DEATH_TIME_COMPANION) if c and c in data.columns), None
    )
    if time_col is None:
        raise ValueError("abx_min_days: the death concept carries no death time")
    value = table.value_column or "death"
    if value in data.columns:
        data = data[_sep3_declared.truthy(data[value])]
    return data[list(ids) + [time_col]].rename(columns={time_col: index_column})


def _callback_susp_inf(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Detect suspected infection (疑似感染).
    
    Supports multiple detection modes via si_mode:
    
    - "and": Both ABX and sampling required (Sepsis-3 standard, default for MIMIC-IV/AUMC)
    - "or": Either ABX or sampling
    - "abx": Only ABX required
    - "samp": Only sampling required
    - "icd_abx": ICD infection diagnosis (定人) + antibiotics (定时) - eICU新策略
    - "auto": Automatically select based on database
    
    Database-specific defaults (si_mode="auto"):
    - MIMIC-IV: "and" (ABX + 血培养, microlab coverage ~95%)
    - eICU: "icd_abx" (ICD感染诊断 + 抗生素, microlab coverage only 1.5%)
    - AUMC: "and" (ABX + 血培养, procedureorderitems coverage ~33%)
    - HiRID: "and" (default)
    
    Args:
        tables: Dictionary with component ICUTable objects:
            - 'abx': Antibiotic data (required)
            - 'samp': Body fluid sampling data (required for "and"/"or"/"samp" modes)
            - 'infection_icd': ICD infection diagnosis data (required for "icd_abx" mode)
        ctx: Callback context with kwargs:
            - si_mode: Detection mode ("and", "or", "abx", "samp", "icd_abx", "auto")
            - abx_win: Time window after ABX for sampling (default 24h): a
              culture at most abx_win AFTER the antibiotic pairs with it; the
              SI time is the antibiotic time.
            - samp_win: Time window after sampling for ABX (default 72h): an
              antibiotic at most samp_win AFTER the culture pairs with it; the
              SI time is the culture time.
            - abx_min_count: Minimum antibiotic administrations required
              within abx_count_win (default 24h); counts administrations.
            - abx_min_days (default None = off): continuous-antibiotic rule of
              YAIB (App. D.3, ``abx_cont``).  An antibiotic at time t counts
              only if, over rolling 24-hour blocks [t, t + abx_min_days x 24 h]
              (ended early by in-hospital death from the ``death`` concept),
              no gap between consecutive administrations or between the last
              one and the window end exceeds abx_max_gap.  Not calendar days.
              Administrations are points (the ``abx`` concept has no
              durations).  Applies to si_mode "and", "or" and "abx"; any other
              resolved mode raises ValueError.
            - abx_max_gap (default 24h; only with abx_min_days).
            - positive_cultures: Whether to require positive cultures
    """
    import logging
    logger = logging.getLogger("easyicu")
    
    # Determine database name
    ds_name = ""
    if ctx is not None and getattr(ctx, "data_source", None) is not None:
        source_cfg = getattr(ctx.data_source, "config", None)
        if source_cfg is not None and hasattr(source_cfg, "name"):
            ds_name = getattr(source_cfg, "name", "") or ""
        else:
            ds_name = getattr(ctx.data_source, "name", "") or ""
    ds_name = ds_name.lower()
    
    # Get si_mode from context kwargs, default to "auto"
    si_mode = ctx.kwargs.get("si_mode", "auto") if ctx and ctx.kwargs else "auto"
    
    # Auto mode: select si_mode based on database
    if si_mode == "auto":
        # Database-specific defaults:
        # - eICU: Use "icd_abx" (ICD感染诊断定人 + 抗生素定时) due to sparse microlab (1.5%)
        # - MIMIC-IV/AUMC: Use "and" (ABX + 血培养, Sepsis-3 standard)
        si_mode = suspected_infection_mode(ds_name)
        if si_mode == "icd_abx":
            logger.info(f"susp_inf: Using si_mode='icd_abx' for {ds_name} (ICD感染诊断 + 抗生素)")
        else:
            logger.debug(f"susp_inf: Using si_mode='and' for {ds_name}")

    declared_kwargs = ctx.kwargs if ctx and ctx.kwargs else {}
    abx_min_days = _sep3_declared.declared_min_days(declared_kwargs.get("abx_min_days"))
    if abx_min_days is not None and si_mode not in _sep3_declared.ABX_CONTINUITY_MODES:
        raise ValueError(
            f"abx_min_days applies to si_mode in {list(_sep3_declared.ABX_CONTINUITY_MODES)}; "
            f"si_mode resolved to {si_mode!r}"
        )
    abx_max_gap = declared_kwargs.get("abx_max_gap")
    if abx_max_gap is not None and abx_min_days is None:
        raise ValueError("abx_max_gap is declared only together with abx_min_days")
    abx_max_gap = _callback_timedelta(24 if abx_max_gap is None else abx_max_gap, -1)
    if abx_max_gap <= pd.Timedelta(0):
        raise ValueError(
            f"abx_max_gap={declared_kwargs.get('abx_max_gap')!r} must be a positive duration"
        )

    required = suspected_infection_inputs(si_mode)
    for name in required:
        if name not in tables:
            return _infection_empty_result(
                tables, ctx, reason_code="required_component_missing",
                evaluation_status="not_evaluable",
            )
        record = table_availability(tables[name], name)
        if record is not None and (record.status == "blocked" or record.missing_tables):
            return _infection_empty_result(
                tables, ctx, reason_code="required_source_table_missing",
                evaluation_status="not_evaluable", source=record,
            )
    if si_mode in {"and", "abx", "icd_abx"} and tables["abx"].data.empty:
        return _evaluated_empty_result(tables, ctx, required)

    unsupported_strict_si_dbs = {"hirid", "sic", "sicdb"}
    samp_data = getattr(tables.get("samp"), "data", None)
    infection_icd_data = getattr(tables.get("infection_icd"), "data", None)
    has_empty_sampling_support = samp_data is not None and samp_data.empty
    has_empty_icd_support = infection_icd_data is None or infection_icd_data.empty

    if (
        ds_name in unsupported_strict_si_dbs
        and si_mode in {"and", "or", "samp"}
        and has_empty_sampling_support
        and has_empty_icd_support
        and ds_name not in _SUSP_INF_UNSUPPORTED_WARNED
    ):
        logger.warning(
            "susp_inf: 数据库 '%s' 当前未提供 `samp`/`infection_icd` 感染证据，严格疑似感染定义不受支持；"
            "本次将返回空结果。若需使用抗生素代理，请显式传入 si_mode='abx'。",
            ds_name,
        )
        _SUSP_INF_UNSUPPORTED_WARNED.add(ds_name)
    
    # ===== eICU新策略: icd_abx (ICD感染诊断定人 + 抗生素定时) =====
    if si_mode == "icd_abx":
        # 获取感染诊断数据 (定人 - 只需要患者有感染诊断即可)
        infection_tbl = tables["infection_icd"]
        abx_tbl = tables["abx"]
        
        # 转换 ID 列。infection_icd 只负责“定人”，疑似感染的
        # 时间轴必须明确来自 ABX。不能使用 _assert_shared_schema 返回的
        # “第一个组件 index”：当 infection_icd 先于 abx 传入时，
        # ABX 小时值会被错标为 diagnosisoffset，并在后续多概念合并
        # 中被当作 stay-level 字段，最终丢失时间。
        id_columns, _, converted_tables = _assert_shared_schema(
            {"infection_icd": infection_tbl, "abx": abx_tbl},
            ctx=ctx,
            convert_ids=True
        )
        
        infection_data = converted_tables["infection_icd"].data.copy()
        abx_data = converted_tables["abx"].data.copy()
        
        # ABX “定时”：以抗生素概念自己的 index metadata 为
        # 唯一时间权威。eICU 在入院对齐后这一列是 canonical
        # charttime；保留 metadata 也使显式 icd_abx 调用不依赖字典顺序。
        abx_idx = converted_tables["abx"].index_column
        if not abx_idx or abx_idx not in abx_data.columns:
            return _infection_empty_result(
                tables, ctx, reason_code="antibiotic_time_index_missing",
                evaluation_status="not_evaluable",
            )
        
        # ICD感染诊断"定人" - 获取有感染诊断的患者列表
        id_col_list = list(id_columns)
        infection_patients = infection_data[id_col_list].drop_duplicates()
        
        # 抗生素"定时" - 获取使用抗生素的时间点。R3: as in the abx/samp
        # path (_process_abx keeps abx >= 1), only a true or positive ABX row
        # times a suspected infection; False, zero and unknown rows do not.
        abx_value = converted_tables["abx"].value_column or "abx"
        if abx_value in abx_data.columns:
            values = abx_data[abx_value]
            numeric = pd.to_numeric(
                values.map(lambda v: float(v) if isinstance(v, (bool, np.bool_)) else v),
                errors="coerce",
            )
            abx_data = abx_data.loc[numeric.gt(0).fillna(False).to_numpy(dtype=bool)]
        abx_events = abx_data[id_col_list + [abx_idx]].drop_duplicates()
        
        # 合并: 有感染诊断的患者 + 使用抗生素的时间点
        # 这意味着: 患者必须有感染诊断，抗生素使用时间即为疑似感染时间
        result = abx_events.merge(infection_patients, on=id_col_list, how="inner")
        result['susp_inf'] = True
        
        logger.info(
            f"susp_inf (icd_abx): {len(infection_patients)} patients with infection ICD, "
            f"{len(result)} suspected infection events"
        )
        
        return _with_evaluated_empty_receipt(_as_icutbl(
            result,
            id_columns=id_columns,
            index_column=abx_idx,
            value_column="susp_inf",
        ), tables, ctx, required)
    
    # ===== 原有策略: and/or/abx/samp =====
    # Convert ID columns if needed (hadm_id → stay_id) before merging
    id_columns, index_column, converted_tables = _assert_shared_schema(
        {"abx": tables["abx"], "samp": tables["samp"]},
        ctx=ctx,
        convert_ids=True
    )
    
    # Use converted tables
    abx_tbl = converted_tables["abx"]
    samp_tbl = converted_tables["samp"]
    
    if index_column is None:
        return _infection_empty_result(
            tables, ctx, reason_code="component_time_index_missing",
            evaluation_status="not_evaluable",
        )
    
    # Standardize time column names
    abx_data = abx_tbl.data.copy()
    samp_data = samp_tbl.data.copy()
    
    if abx_tbl.index_column and abx_tbl.index_column != index_column and abx_tbl.index_column in abx_data.columns:
        abx_data = abx_data.rename(columns={abx_tbl.index_column: index_column})
    if samp_tbl.index_column and samp_tbl.index_column != index_column and samp_tbl.index_column in samp_data.columns:
        samp_data = samp_data.rename(columns={samp_tbl.index_column: index_column})
    
    if abx_min_days is not None:
        abx_data = _sep3_declared.continuous_antibiotic_anchors(
            abx_data, list(id_columns), index_column,
            min_days=abx_min_days, max_gap=abx_max_gap,
            death=_susp_inf_death_times(tables, ctx, abx_tbl, index_column),
            value_col=abx_tbl.value_column or "abx",
        )

    # Get other parameters from kwargs
    kwargs = ctx.kwargs if ctx and ctx.kwargs else {}
    abx_count_win = _callback_timedelta(kwargs.get("abx_count_win"), 24)
    abx_win = _callback_timedelta(kwargs.get("abx_win"), 24)
    samp_win = _callback_timedelta(kwargs.get("samp_win"), 72)
    abx_min_count = _callback_int(kwargs.get("abx_min_count"), 1)
    positive_cultures = _callback_bool(kwargs.get("positive_cultures"), False)
    keep_components = _callback_bool(kwargs.get("keep_components"), False)

    if positive_cultures:
        raise ValueError(
            "positive_cultures=True requires event-level culture-result timing, "
            "which the harmonized `samp` concept intentionally does not encode; "
            "use the separate admission-level `culture_positive` endpoint for "
            "stratification, or provide an explicitly time-indexed positive-"
            "culture component"
        )

    result = susp_inf_detector(
        abx=abx_data,
        samp=samp_data,
        id_cols=list(id_columns),
        index_col=index_column,
        si_mode=si_mode,
        abx_count_win=abx_count_win,
        abx_win=abx_win,
        samp_win=samp_win,
        abx_min_count=abx_min_count,
        positive_cultures=positive_cultures,
        keep_components=keep_components,
    )

    return _with_evaluated_empty_receipt(
        _as_icutbl(result, id_columns=id_columns, index_column=index_column, value_column="susp_inf"),
        tables, ctx, required,
    )


def _callback_mimic_sep3(tables, ctx):
    disposition = _sepsis_infection_disposition(tables, ctx, ("sofa", "susp_inf"))
    if disposition is not None:
        return disposition
    if "sofa" not in tables or "susp_inf" not in tables:
        return _infection_empty_result(
            tables,
            ctx,
            reason_code="required_component_missing",
            evaluation_status="not_evaluable",
        )
    id_columns, index_column, converted_tables = _assert_shared_schema(
        {"sofa": tables["sofa"], "susp_inf": tables["susp_inf"]},
        ctx=ctx,
        convert_ids=True,
    )
    if "sofa" not in converted_tables or "susp_inf" not in converted_tables:
        return _evaluated_empty_result(tables, ctx, ("sofa", "susp_inf"))
    sofa_tbl = converted_tables["sofa"]
    susp_tbl = converted_tables["susp_inf"]
    sofa_data = sofa_tbl.data.copy()
    susp_data = susp_tbl.data.copy()
    if (
        sofa_tbl.index_column
        and sofa_tbl.index_column != index_column
        and sofa_tbl.index_column in sofa_data.columns
    ):
        sofa_data = sofa_data.rename(columns={sofa_tbl.index_column: index_column})
    if (
        susp_tbl.index_column
        and susp_tbl.index_column != index_column
        and susp_tbl.index_column in susp_data.columns
    ):
        susp_data = susp_data.rename(columns={susp_tbl.index_column: index_column})
    sep3_index = coalesce(sofa_tbl.index_column, susp_tbl.index_column, index_column)
    kwargs = ctx.kwargs or {}
    result = sep3_detector(
        sofa_data,
        susp_data,
        list(id_columns),
        sep3_index,
        si_window="any",
        delta_fun=_sep3_declared.delta_zero_baseline,
        sofa_thresh=_callback_int(
            kwargs.get("sofa_thresh", kwargs.get("delta_sofa")), 2
        ),
        si_lwr=_callback_timedelta(kwargs.get("si_lwr"), pd.Timedelta(hours=48)),
        si_upr=_callback_timedelta(kwargs.get("si_upr"), pd.Timedelta(hours=24)),
        keep_components=_callback_bool(kwargs.get("keep_components"), False),
        event_order=["_si_time", "_sofa_time"],
        event_columns={"suspected_infection_time": "_si_time"},
    )
    return _with_evaluated_empty_receipt(
        _as_icutbl(
            result,
            id_columns=id_columns,
            index_column=index_column,
            value_column="sep3",
        ),
        tables,
        ctx,
        ("sofa", "susp_inf"),
    )


def _callback_mimic_susp_inf(tables, ctx):
    from ..scores.sepsis_mimic import mimic_suspicion

    ids = _normalize_patient_ids(ctx.patient_ids, "stay_id")
    result = mimic_suspicion(ctx.data_source, ids)
    if result is not None:
        native = _as_icutbl(
            result, id_columns=["stay_id"], index_column="charttime", value_column="susp_inf"
        )
        return _with_evaluated_empty_receipt(native, tables, ctx, ("abx", "samp"))
    return _callback_susp_inf(tables, ctx)

def _callback_gcs(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """
    Calculate GCS (Glasgow Coma Scale) with sed_impute logic.
    
    Replicates R ricu's GCS callback logic:
    - valid_win = hours(6L): Apply LOCF within a 6-hour window
    - sed_impute="max" (default): Intubated patients get GCS=15
    - sed_impute="none": Use actual measured values
    - set_na_max=True (default): Fill remaining NA with max values (egcs=4, mgcs=6, vgcs=5)
    
    Args:
        tables: Dictionary containing GCS component tables (egcs, mgcs, vgcs, tgcs, ett_gcs)
        ctx: Callback context with kwargs like sed_impute, set_na_max
    
    Returns:
        ICUTable with GCS values
    """
    # 🔧 FIX: R ricu separates ett_gcs from the main GCS components merge
    # R code: sed <- res[[cnc[5L]]]  # Store ett_gcs separately
    #         res <- reduce(merge, res[cnc[-5L]], all = TRUE)  # Merge only egcs, vgcs, mgcs, tgcs
    # This prevents ett_gcs (which is expanded hourly from mech_vent) from adding extra time points
    
    # Separate ett_gcs from other components
    ett_gcs_table = tables.pop("ett_gcs", None)
    
    # Merge only the GCS components (egcs, vgcs, mgcs, tgcs)
    data, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    ds_name = ""
    if ctx is not None and getattr(ctx, "data_source", None) is not None:
        source_cfg = getattr(ctx.data_source, "config", None)
        if source_cfg is not None and hasattr(source_cfg, "name"):
            ds_name = getattr(source_cfg, "name", "") or ""
        else:
            ds_name = getattr(ctx.data_source, "name", "") or ""
    ignore_tgcs = ds_name.lower() in {"miiv", "mimiciv"}
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + ["gcs"]
        return _as_icutbl(pd.DataFrame(columns=cols).astype({"gcs": "float64"}), id_columns=id_columns, index_column=index_column, value_column="gcs")

    # Get parameters from context (matching R ricu defaults)
    sed_impute = ctx.kwargs.get("sed_impute", "max")
    set_na_max = ctx.kwargs.get("set_na_max", True)
    valid_win = ctx.kwargs.get("valid_win", 6.0)  # 6 hours, default in R ricu
    
    # CRITICAL: Apply LOCF within valid_win before processing
    # R ricu: slide(res, !!expr, before = valid_win) where expr = substitute(lapply(.SD, fun), list(fun = locf))
    gcs_components = ["egcs", "vgcs", "mgcs", "tgcs"]
    available_components = [c for c in gcs_components if c in data.columns]
    if available_components and index_column:
        data = _apply_locf_window(
            data=data,
            id_columns=id_columns,
            index_column=index_column,
            value_columns=available_components,
            window_hours=valid_win,
        )

    tgcs = None if ignore_tgcs else pd.to_numeric(data.get("tgcs"), errors="coerce")
    egcs = pd.to_numeric(data.get("egcs"), errors="coerce")
    mgcs = pd.to_numeric(data.get("mgcs"), errors="coerce")
    vgcs = pd.to_numeric(data.get("vgcs"), errors="coerce")
    
    # Ensure all GCS components are Series (pd.to_numeric may return scalar for single-row data)
    # Use repeat() to broadcast scalar to match data.index length
    if tgcs is not None and not isinstance(tgcs, pd.Series):
        tgcs = pd.Series(np.repeat(tgcs, len(data.index)), index=data.index, dtype=float)
    if egcs is not None and not isinstance(egcs, pd.Series):
        egcs = pd.Series(np.repeat(egcs, len(data.index)), index=data.index, dtype=float)
    if mgcs is not None and not isinstance(mgcs, pd.Series):
        mgcs = pd.Series(np.repeat(mgcs, len(data.index)), index=data.index, dtype=float)
    if vgcs is not None and not isinstance(vgcs, pd.Series):
        vgcs = pd.Series(np.repeat(vgcs, len(data.index)), index=data.index, dtype=float)
    
    # ricu gcs: ``sed <- sed[is_true(ett_gcs), ]``, ``expand(sed, aggregate =
    # "any")`` onto the hourly grid (start through re_time(start + dur)
    # inclusive), then ``merge(res, sed, all.x = TRUE)``: only the component
    # rows' own hours are marked, no row is added. The window owner reads the
    # declared dur_var unit; reading eICU's 360 minutes as hours marked GCS
    # rows up to 15 days later as sedated (r13gcs).
    ett_gcs = None
    if ett_gcs_table is not None and index_column and index_column in data.columns:
        from .window_expansion import publish_inclusive_any_window

        interval_hours = 1.0
        if ctx is not None and ctx.interval is not None and hasattr(ctx.interval, "total_seconds"):
            interval_hours = ctx.interval.total_seconds() / 3600.0 or 1.0
        published = publish_inclusive_any_window(ett_gcs_table, "ett_gcs", interval_hours)
        cells = getattr(published, "data", published)
        cell_time = getattr(published, "index_column", None)
        keys = [column for column in id_columns if column in cells.columns]
        if (
            "ett_gcs" in cells.columns
            and cell_time in cells.columns
            and keys == list(id_columns)
        ):
            cells = cells.loc[cells["ett_gcs"].astype(bool), [*keys, cell_time]]
            cells = cells.rename(columns={cell_time: index_column})
            if cells.empty:
                # A batch without a TRUE window marks no hour. Its empty frame
                # may carry a placeholder datetime index (the empty fwd_concept
                # branch), which must not be cast onto the hour clock (r13gcsfix:
                # streamed eICU batches failed with "Cannot cast DatetimeArray").
                data["ett_gcs"] = False
                ett_gcs = data["ett_gcs"]
            else:
                if pd.api.types.is_numeric_dtype(data[index_column]) != pd.api.types.is_numeric_dtype(cells[index_column]):
                    raise ValueError(
                        "gcs_ett_clock_mismatch: ett_gcs windows and GCS components "
                        f"use different clocks ({cells[index_column].dtype} vs "
                        f"{data[index_column].dtype})"
                    )
                if pd.api.types.is_numeric_dtype(data[index_column]):
                    cells[index_column] = cells[index_column].astype(data[index_column].dtype)
                cells = cells.drop_duplicates()
                cells["ett_gcs"] = True
                data = data.merge(cells, on=[*keys, index_column], how="left")
                data["ett_gcs"] = data["ett_gcs"].astype("boolean").fillna(False).astype(bool)
                ett_gcs = data["ett_gcs"]

    # CRITICAL FIX: Replicate R ricu's sed_impute logic
    # If sed_impute="max" (default) and patient is intubated, set tgcs=15
    # 🔧 FIX 2025-02: For MIIV/MIMICIV, ett_gcs pipeline (mech_vent→vent_ind) is
    # unreliable — use vgcs==1 ("No verbal response" = likely intubated) as proxy.
    # This matches R's sed_impute behavior ~98% of the time for these databases.
    if sed_impute == "max":
        is_intubated = None
        if ignore_tgcs:
            # MIIV/MIMICIV: airway evidence (ett_gcs) decides row by row.  The
            # vgcs==1 proxy used when a batch had no ETT row at all made a
            # stay's GCS depend on which stays shared its batch (2026-11-04
            # audit round 4, R4-110); a verbal score of 1 is not an airway.
            if ett_gcs is not None and isinstance(ett_gcs, pd.Series):
                is_intubated = ett_gcs.where(ett_gcs.notna(), False).astype(bool)
        elif ett_gcs is not None:
            is_intubated = ett_gcs.where(ett_gcs.notna(), False).astype(bool)
        
        if is_intubated is not None and is_intubated.any():
            if tgcs is None:
                tgcs = pd.Series(np.nan, index=data.index, dtype=float)
            if not isinstance(tgcs, pd.Series):
                tgcs = pd.Series(tgcs, index=data.index, dtype=float)
            else:
                tgcs = tgcs.copy()
            tgcs[is_intubated] = 15.0
    
    # Ensure all GCS components are Series with proper index for operations
    if egcs is not None and not isinstance(egcs, pd.Series):
        egcs = pd.Series(egcs, index=data.index, dtype=float)
    if mgcs is not None and not isinstance(mgcs, pd.Series):
        mgcs = pd.Series(mgcs, index=data.index, dtype=float)
    if vgcs is not None and not isinstance(vgcs, pd.Series):
        vgcs = pd.Series(vgcs, index=data.index, dtype=float)

    # If set_na_max=True, fill NA component values with maximum scores
    # R ricu unconditionally fills all NA components with max values
    if set_na_max:
        if egcs is not None:
            egcs = egcs.fillna(4.0)
        if mgcs is not None:
            mgcs = mgcs.fillna(6.0)
        if vgcs is not None:
            vgcs = vgcs.fillna(5.0)

    # Calculate GCS: use tgcs if available AND valid (>=3), otherwise sum components
    combined = pd.Series(index=data.index, dtype=float)
    
    if tgcs is not None:
        valid_tgcs = tgcs.where((tgcs >= 3) | tgcs.isna())
        combined = valid_tgcs.copy()
    
    # For rows where tgcs is NA or invalid (<3), calculate from components
    if egcs is not None and mgcs is not None and vgcs is not None:
        component_sum = egcs.add(mgcs, fill_value=np.nan).add(vgcs, fill_value=np.nan)
        combined = combined.fillna(component_sum)
    
    # Final NA fill with max GCS=15
    if set_na_max:
        combined = combined.fillna(15.0)

    # Use ctx.concept_name to support both 'gcs' and 'tgcs' concepts
    output_col = ctx.concept_name if ctx is not None else "gcs"
    data[output_col] = combined
    cols = id_columns + ([index_column] if index_column else []) + [output_col]
    frame = data[cols].dropna(subset=[output_col])
    
    # Remove duplicate timestamps (outer merge may create duplicates)
    # Keep first occurrence for each (admissionid, measuredat) pair
    dedup_cols = list(id_columns) + ([index_column] if index_column else [])
    frame = frame.drop_duplicates(subset=dedup_cols, keep='first')
    
    return _as_icutbl(frame.reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column=output_col)

from ..callbacks import uo_all_windows

def _callback_rrt_criteria(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Determine if patient meets RRT criteria but not receiving RRT.
    
    SOFA-2 RRT criteria (footnote p):
    - Base kidney injury: Creatinine > 1.2 mg/dL OR oliguria (<0.3 mL/kg/h) for >6 hours
    - PLUS at least one of:
      * Serum potassium ≥ 6.0 mmol/L
      * Metabolic acidosis: pH ≤ 7.20 AND HCO3 ≤ 12 mmol/L
    - AND NOT currently receiving RRT
    
    This is a computed concept that requires crea, uo_6h, uo_12h, uo_24h, potassium, ph, bicarb, and rrt.
    
    ⚡ 性能优化: 依赖概念应该在调用前就已加载好,避免在callback中递归加载
    """
    # ⚡ 优化: 检查是否所有依赖都已提供,如果缺失则一次性批量加载
    # 注意：uo_6h/12h/24h 是计算概念，依赖 urine 和 weight
    # 为了避免递归调用 load_concepts 导致重复加载 urine/weight，我们手动处理这些依赖
    
    direct_deps = ["crea", "potassium", "ph", "bicarb", "rrt"]
    uo_deps = ["uo_6h", "uo_12h", "uo_24h"]
    
    # 检查缺失的直接依赖
    missing_direct = [c for c in direct_deps if c not in tables]
    
    # 检查缺失的UO依赖
    missing_uo = [c for c in uo_deps if c not in tables]
    
    # 如果有缺失的UO依赖，我们需要 urine 和 weight
    if missing_uo:
        if "urine" not in tables:
            missing_direct.append("urine")
        if "weight" not in tables:
            missing_direct.append("weight")
    
    if missing_direct:
        # ⚡ 批量加载所有缺失的基础概念
        try:
            loaded = ctx.resolver.load_concepts(
                missing_direct,
                ctx.data_source,
                merge=False,
                aggregate=None,
                patient_ids=ctx.patient_ids,
                interval=ctx.interval,
            )
            # 将加载的概念添加到tables
            if isinstance(loaded, dict):
                tables.update(loaded)
            elif isinstance(loaded, ICUTable) and len(missing_direct) == 1:
                tables[missing_direct[0]] = loaded
        except (KeyError, ValueError) as e:
            # Without urine/weight the urine-output criteria would silently
            # drop out of the RRT definition.
            raise RuntimeError(
                f"rrt_dependency_load_failed: {missing_direct} ({type(e).__name__}: {e})"
            ) from e
    
    # 手动计算缺失的 UO 概念，避免递归调用 load_concepts
    if missing_uo and "urine" in tables and "weight" in tables:
        urine_tbl = tables["urine"]
        weight_tbl = tables["weight"]
        
        # 确保数据不为空
        if not urine_tbl.data.empty and not weight_tbl.data.empty:
            # 提取DataFrame并确保列名正确
            urine_df = urine_tbl.data.copy()
            weight_df = weight_tbl.data.copy()
            
            # 确保urine列名为'urine'
            urine_val_col = urine_tbl.value_column or "urine"
            if urine_val_col != "urine" and urine_val_col in urine_df.columns:
                urine_df = urine_df.rename(columns={urine_val_col: "urine"})
            elif "urine" not in urine_df.columns:
                # 尝试找到值列
                cols = [c for c in urine_df.columns if c not in urine_tbl.id_columns and c != urine_tbl.index_column]
                if cols:
                    urine_df = urine_df.rename(columns={cols[0]: "urine"})
            
            # 确保weight列名为'weight'
            weight_val_col = weight_tbl.value_column or "weight"
            if weight_val_col != "weight" and weight_val_col in weight_df.columns:
                weight_df = weight_df.rename(columns={weight_val_col: "weight"})
            elif "weight" not in weight_df.columns:
                # 尝试找到值列
                cols = [c for c in weight_df.columns if c not in weight_tbl.id_columns and c != weight_tbl.index_column]
                if cols:
                    weight_df = weight_df.rename(columns={cols[0]: "weight"})
            
            # ⚡ PERF: Compute all 3 UO windows in a single merge+sort+groupby
            source_is_rate = (
                getattr(
                    getattr(ctx.data_source, "config", None),
                    "name",
                    "",
                )
                == "hirid"
            )
            uo_results = uo_all_windows(
                urine_df,
                weight_df,
                interval=ctx.interval,
                source_is_rate=source_is_rate,
            )
            assessment = assess_urine_windows(
                urine_df, weight_df, id_columns=urine_tbl.id_columns,
                time_column=urine_tbl.index_column,
                interval=ctx.interval or pd.Timedelta(hours=1), source_is_rate=source_is_rate,
            )
            keys = list(urine_tbl.id_columns) + [urine_tbl.index_column]
            for uo_name in missing_uo:
                if uo_name in uo_results:
                    enriched = uo_results[uo_name].merge(
                        assessment[keys + urine_evidence_columns(uo_name)].rename(
                            columns={f"{uo_name}_covered_h": f"{uo_name}_assessment_covered_h"}
                        ),
                        on=keys, how="left", validate="many_to_one",
                    )
                    tables[uo_name] = _as_icutbl(enriched, id_columns=urine_tbl.id_columns, index_column=urine_tbl.index_column, value_column=uo_name)
    
    # 🔧 FIX: 如果所有依赖都加载失败，返回空表而不是报错
    if not tables:
        # 使用数据库特定的默认 ID 列
        default_id_col = 'stay_id'
        if ctx and hasattr(ctx, 'data_source') and ctx.data_source:
            db_name = getattr(ctx.data_source.config, 'name', '')
            if db_name == 'eicu':
                default_id_col = 'patientunitstayid'
            elif db_name == 'aumc':
                default_id_col = 'admissionid'
            elif db_name == 'hirid':
                default_id_col = 'patientid'
            elif db_name in ['sic', 'sicdb']:
                default_id_col = 'CaseID'
            elif db_name == 'mimic':
                default_id_col = 'icustay_id'
        return _as_icutbl(
            pd.DataFrame(columns=[default_id_col, 'charttime', 'rrt_criteria']),
            id_columns=[default_id_col],
            index_column='charttime',
            value_column='rrt_criteria'
        )
    
    # Merge all tables
    data, id_columns, index_column = _merge_tables(
        tables, ctx=ctx, how="outer",
        sidecar_columns={"uo_6h": [col for col in urine_evidence_columns("uo_6h")
                                    if "uo_6h" in tables and col in tables["uo_6h"].data]},
    )
    
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + ["rrt_criteria"]
        return _as_icutbl(pd.DataFrame(columns=cols), id_columns=id_columns, index_column=index_column, value_column="rrt_criteria")
    
    # The shared interval assessment supplies strictly >6 h oliguria evidence.
    crea = pd.to_numeric(data.get("crea", pd.Series(np.nan, index=data.index)), errors="coerce")
    potassium = pd.to_numeric(data.get("potassium", pd.Series(np.nan, index=data.index)), errors="coerce")
    ph = pd.to_numeric(data.get("ph", pd.Series(np.nan, index=data.index)), errors="coerce")
    hco3 = pd.to_numeric(data.get("bicarb", pd.Series(np.nan, index=data.index)), errors="coerce")
    
    # Check if receiving RRT - handle both boolean and numeric types
    rrt_series = data.get("rrt")
    if rrt_series is not None and len(rrt_series) > 0:
        # Convert to boolean, treating NaN/NA/0 as False
        # First convert to numeric if needed, then to bool
        if pd.api.types.is_bool_dtype(rrt_series) or str(rrt_series.dtype) == 'boolean':
            # Boolean type - fill NA with False
            rrt_active = rrt_series.fillna(False).astype(bool)
        elif pd.api.types.is_numeric_dtype(rrt_series):
            rrt_active = (rrt_series.fillna(0) > 0).astype(bool)
        else:
            rrt_active = rrt_series.fillna(False).astype(bool)
    else:
        rrt_active = pd.Series(False, index=data.index, dtype=bool)
    
    # Creatinine and urine are independent alternatives for base injury.
    # Converted creatinine (AUMC/HiRID umol/L) sits on decimal boundaries (lead-r13 A8).
    aki_crea = gt(crea, 1.2).fillna(False)
    aki_oligo = data.get("uo_6h_oliguria_gt6h", pd.Series(False, index=data.index)).eq(True).fillna(False)
    base_injury = aki_crea | aki_oligo
    
    # Electrolyte/acid-base crisis
    hyperkalemia = (potassium >= 6.0).fillna(False)
    acidosis = ((ph <= 7.20) & (hco3 <= 12)).fillna(False)
    crisis = hyperkalemia | acidosis
    
    # Meets RRT criteria = base injury + crisis - NOT on RRT
    meets_criteria = base_injury & crisis & (~rrt_active)

    # ``_merge_tables(..., how="outer")`` can retain an admission-level
    # dependency row without an event time.  Comparisons against its missing
    # measurements evaluate to False, which previously published one synthetic
    # ``rrt_criteria=False`` row at charttime=NULL.  A time-dependent criterion
    # cannot be asserted at an unknown time: discard negative merge artifacts
    # and fail loudly if a future path ever computes a positive untimed event.
    if index_column and index_column in data.columns:
        missing_time = data[index_column].isna()
        positive_missing_time = missing_time & meets_criteria
        if bool(positive_missing_time.any()):
            sample_ids = (
                data.loc[positive_missing_time, id_columns]
                .drop_duplicates()
                .head(5)
                .to_dict(orient="records")
            )
            raise ValueError(
                "rrt_criteria produced positive rows without an event time; "
                f"sample identifiers={sample_ids}"
            )
        data = data.loc[~missing_time].copy()
        meets_criteria = meets_criteria.loc[~missing_time]
    elif bool(meets_criteria.any()):
        raise ValueError("rrt_criteria produced positive rows without a time axis")
    else:
        cols = id_columns + ["rrt_criteria"]
        return _as_icutbl(
            pd.DataFrame(columns=cols),
            id_columns=id_columns,
            index_column=None,
            value_column="rrt_criteria",
        )
    
    data["rrt_criteria"] = meets_criteria
    cols = id_columns + ([index_column] if index_column else []) + ["rrt_criteria"]
    frame = data[cols].dropna(subset=["rrt_criteria"])
    return _as_icutbl(frame.reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column="rrt_criteria")

def _callback_urine_mlkgph(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Compute weight-normalized urine output rate (mL/kg/h) over a 1-hour window.

    Historical name kept for backward compatibility; the SOFA-2 pipeline
    prefers ``uo_6h`` / ``uo_12h`` / ``uo_24h``. Previously this callback
    returned NaN, silently dropping a real feature; it now delegates to
    the same windowed-average helper used by ``uo_6h`` so callers that
    still resolve ``urine_mlkgph`` receive a real value.
    """
    result = _callback_uo_window(tables, ctx, window_hours=1, output_col="uo_1h")
    df = result.data.rename(columns={"uo_1h": "urine_mlkgph"})
    return _as_icutbl(
        df.reset_index(drop=True),
        id_columns=list(result.id_columns),
        index_column=result.index_column,
        value_column="urine_mlkgph",
    )

@dataclass
class _UrineAssessmentCacheEntry:
    urine: weakref.ReferenceType
    weight: weakref.ReferenceType
    data: pd.DataFrame


def _shared_urine_assessment(urine_tbl, weight_tbl, ctx, source_is_rate):
    """Share all three receipts within the resolver's byte-bounded request cache.

    Weak input references prevent object-ID reuse from returning stale evidence
    and do not keep source frames alive after the resolver evicts them. The
    existing data-cache cleanup releases the assessment at the request boundary.
    """
    urine = urine_tbl.data
    weight = weight_tbl.data if weight_tbl else pd.DataFrame()
    interval = ctx.interval or pd.Timedelta(hours=1)

    def compute():
        return assess_urine_windows(
            urine, weight, id_columns=urine_tbl.id_columns,
            time_column=urine_tbl.index_column, interval=interval,
            source_is_rate=source_is_rate,
        )

    resolver = ctx.resolver
    if not hasattr(resolver, "_bounded_cache_store"):
        return compute()
    key = (
        "urine_assessment", id(urine), id(weight), tuple(urine_tbl.id_columns),
        urine_tbl.index_column, pd.Timedelta(interval), source_is_rate,
    )
    with resolver._cache_lock:
        entry = resolver._concept_data_cache.get(key)
        if (
            isinstance(entry, _UrineAssessmentCacheEntry)
            and entry.urine() is urine and entry.weight() is weight
        ):
            resolver._cache_touch("data", key)
            return entry.data
        data = compute()
        resolver._bounded_cache_store(
            "data", key, _UrineAssessmentCacheEntry(weakref.ref(urine), weakref.ref(weight), data),
        )
        return data


def _callback_uo_window(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
    window_hours: int,
    output_col: str,
) -> ICUTable:
    """Generic callback for windowed urine output (uo_6h, uo_12h, uo_24h).
    
    Computes rolling average urine output over specified window in mL/kg/h.
    Uses the uo_6h, uo_12h, uo_24h functions from callbacks.py.
    """
    from ..callbacks import _urine_window_avg
    
    # Inputs the caller did not pass are loaded gridded on ctx.interval, the
    # path a standalone single-module run takes, whether or not the raw cache
    # is warm (B-CACHE-WARMTH).
    required = ["urine", "weight"]
    missing = [c for c in required if c not in tables]
    if missing:
        tables.update(ctx.resolver.load_callback_inputs(
            getattr(ctx, "concept_name", None) or f"uo_{window_hours}h", missing, ctx.data_source,
            ctx.patient_ids, ctx.interval,
        ))
    
    urine_tbl = tables.get("urine")
    weight_tbl = tables.get("weight")
    
    if urine_tbl is None or urine_tbl.data.empty:
        # Return empty table - get ID columns from data_source
        id_cols = []
        # Prefer patientunitstayid when available (eICU)
        if weight_tbl is not None and 'patientunitstayid' in weight_tbl.data.columns:
            id_cols = ['patientunitstayid']
        elif urine_tbl is not None and 'patientunitstayid' in urine_tbl.data.columns:
            id_cols = ['patientunitstayid']
        else:
            try:
                id_candidate = getattr(getattr(ctx.data_source, 'config', None), 'id_configs', {}).get('icustay')
                if hasattr(id_candidate, 'id'):
                    id_cols = [id_candidate.id]
            except Exception:
                id_cols = []
        if not id_cols:
            id_cols = ["stay_id"]

        index_col = urine_tbl.index_column if urine_tbl and urine_tbl.index_column else "charttime"
        cols = id_cols + [index_col] + [output_col]
        frame = pd.DataFrame(columns=cols)
        return _as_icutbl(
            frame,
            id_columns=id_cols,
            index_column=index_col,
            value_column=output_col
        )
    
    # Call the actual callback function from callbacks.py
    min_hours = max(1, window_hours // 2)
    source_is_rate = (
        getattr(
            getattr(ctx.data_source, "config", None),
            "name",
            "",
        )
        == "hirid"
    )
    shared_windows = (6, 12, 24)
    if hasattr(ctx.resolver, "_bounded_cache_store") and window_hours in shared_windows:
        from ..scores.urine_output import shared_descriptive_windows

        requested = getattr(ctx.resolver._thread_local, "requested_names", None)
        if requested is not None:
            required = set(ctx.resolver._expand_dependencies(requested))
            shared_windows = tuple(w for w in shared_windows if f"uo_{w}h" in required)
        # A single requested window retains its single-window work/memory.
        # Multi-window requests integrate the shared source once per stay.
        if len(shared_windows) > 1 and window_hours in shared_windows:
            result_df = shared_descriptive_windows(
                urine_tbl.data, weight_tbl.data if weight_tbl else pd.DataFrame(),
                [(w, max(1, w // 2)) for w in shared_windows], resolver=ctx.resolver,
                requested_window=window_hours,
                interval=ctx.interval or pd.Timedelta(hours=1), source_is_rate=source_is_rate,
            )[output_col].copy()
        else:
            shared_windows = ()
    else:
        shared_windows = ()
    if not shared_windows:
        result_df = _urine_window_avg(
            urine=urine_tbl.data,
            weight=weight_tbl.data if weight_tbl else pd.DataFrame(),
            window_hours=window_hours,
            min_hours=min_hours,
            interval=ctx.interval or pd.Timedelta(hours=1),
            source_is_rate=source_is_rate,
        )
    
    if not result_df.empty and window_hours in (6, 12, 24):
        assessment = _shared_urine_assessment(urine_tbl, weight_tbl, ctx, source_is_rate)
        keys = list(urine_tbl.id_columns) + [urine_tbl.index_column]
        result_df = result_df.merge(
            assessment[keys + urine_evidence_columns(output_col)].rename(
                columns={f"{output_col}_covered_h": f"{output_col}_assessment_covered_h"}
            ),
            on=keys, how="left", validate="many_to_one",
        )

    if result_df.empty:
        return _as_icutbl(
            result_df,
            id_columns=list(urine_tbl.id_columns),
            index_column=urine_tbl.index_column,
            value_column=output_col
        )
    
    return _as_icutbl(
        result_df.reset_index(drop=True),
        id_columns=list(urine_tbl.id_columns),
        index_column=urine_tbl.index_column,
        value_column=output_col
    )

def _callback_uo_6h(tables: Dict[str, ICUTable], ctx: ConceptCallbackContext) -> ICUTable:
    """6-hour rolling average urine output (mL/kg/h)."""
    return _callback_uo_window(tables, ctx, window_hours=6, output_col="uo_6h")

def _callback_uo_12h(tables: Dict[str, ICUTable], ctx: ConceptCallbackContext) -> ICUTable:
    """12-hour rolling average urine output (mL/kg/h)."""
    return _callback_uo_window(tables, ctx, window_hours=12, output_col="uo_12h")

def _callback_uo_24h(tables: Dict[str, ICUTable], ctx: ConceptCallbackContext) -> ICUTable:
    """24-hour rolling average urine output (mL/kg/h)."""
    return _callback_uo_window(tables, ctx, window_hours=24, output_col="uo_24h")

def _callback_sum_components(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Sum multiple component tables together (e.g., for GCS total = eye + motor + verbal).
    
    R ricu's sum_components() is a plain sum of sub-concepts. NaN propagates:
    if ANY sub-component is NaN at a given time point, the result is NaN.
    The set_na_max logic (filling missing GCS components with max values)
    belongs exclusively in the gcs() callback, NOT here.
    """
    
    if not tables:
        raise ValueError("sum_components requires at least one input table")
    
    # Merge all tables
    data, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    
    # Create output column name from context
    output_col = ctx.concept_name
    
    if data.empty:
        cols = id_columns + ([index_column] if index_column else []) + [output_col]
        return _as_icutbl(pd.DataFrame(columns=cols).astype({output_col: "float64"}), id_columns=id_columns, index_column=index_column, value_column=output_col)
    
    # Sum all component columns
    component_cols = [tbl.value_column or name for name, tbl in tables.items()]
    
    # Plain sum with NaN propagation (matches R ricu's sum_components behavior).
    # If any component is NaN, the result is NaN for that row.
    available_cols = [c for c in component_cols if c in data.columns]
    if available_cols:
        data[output_col] = data[available_cols].apply(
            lambda row: row.sum() if row.notna().all() else np.nan, axis=1
        )
    else:
        data[output_col] = np.nan
    
    # Keep only rows where we have at least some data
    mask = pd.Series(False, index=data.index)
    for col in component_cols:
        if col in data.columns:
            mask |= data[col].notna()
    
    data = data[mask]

    cols = id_columns + ([index_column] if index_column else []) + [output_col]
    frame = data[cols].dropna(subset=[output_col])
    return _as_icutbl(frame.reset_index(drop=True), id_columns=id_columns, index_column=index_column, value_column=output_col)

def _callback_miiv_icu_patients_filter(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Filter MIMIC-IV cohorts so demographics align with ICU stay IDs."""

    from ..datasource import ICUDataSource

    database = ctx.database if ctx.database else "miiv"
    if database != "miiv":
        return next(iter(tables.values()))

    try:
        ds = ICUDataSource.get_instance(database)
        icustays_df = ds.load_table("icustays", columns=["stay_id", "subject_id"])
        if icustays_df.empty:
            main_table = next(iter(tables.values()))
            from ..table import IdTbl

            cols = ["stay_id"] + [col for col in main_table.columns if col != "subject_id"]
            return IdTbl(pd.DataFrame(columns=cols), id_vars=["stay_id"])

        main_table = next(iter(tables.values()))
        data_df = main_table.to_pandas()
        if "subject_id" in data_df.columns and "subject_id" in icustays_df.columns:
            merged = icustays_df.merge(
                data_df.astype({ "subject_id": icustays_df["subject_id"].dtype }),
                on="subject_id",
                how="inner",
            )
            merged = merged.drop(columns=["subject_id"], errors="ignore")
            merged = merged.set_index("stay_id")
            from ..table import IdTbl

            return IdTbl(merged, id_vars=["stay_id"])
        return main_table
    except TYPED_VALUE_FAILURES:
        raise
    except Exception:
        return next(iter(tables.values()))

def _callback_driving_pressure(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate driving pressure (Plateau Pressure - PEEP).
    
    Driving pressure is a key ventilator parameter associated with mortality
    in ARDS patients. It represents the pressure applied to expand the lungs
    beyond PEEP.
    
    Args:
        tables: Dictionary containing 'plateau_pres' and 'peep' tables
        ctx: Callback context with database and other information
        
    Returns:
        ICUTable with driving_pres column (cmH2O)
        
    References:
        Amato et al., NEJM 2015 - Driving Pressure and Survival in ARDS
    """
    from easyicu.callbacks import driving_pressure
    import logging
    logger = logging.getLogger(__name__)
    
    # Get the input tables
    plateau_tbl = tables.get('plateau_pres')
    peep_tbl = tables.get('peep')
    
    if plateau_tbl is None or peep_tbl is None:
        # Return empty table
        return ICUTable(
            data=pd.DataFrame(columns=['stay_id', 'charttime', 'driving_pres']),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='driving_pres'
        )
    
    # Convert to pandas DataFrame
    if hasattr(plateau_tbl, 'to_dataframe'):
        plateau_df = plateau_tbl.to_dataframe()
    elif hasattr(plateau_tbl, 'data'):
        plateau_df = plateau_tbl.data
    else:
        plateau_df = plateau_tbl
    
    if hasattr(peep_tbl, 'to_dataframe'):
        peep_df = peep_tbl.to_dataframe()
    elif hasattr(peep_tbl, 'data'):
        peep_df = peep_tbl.data
    else:
        peep_df = peep_tbl
    
    # Ensure DataFrames (not ICUTable)
    if hasattr(plateau_df, 'data'):
        plateau_df = plateau_df.data
    if hasattr(peep_df, 'data'):
        peep_df = peep_df.data
    
    # Debug: check columns
    logger.debug(f"driving_pres callback: plateau_df columns={plateau_df.columns.tolist()}, shape={plateau_df.shape}")
    logger.debug(f"driving_pres callback: peep_df columns={peep_df.columns.tolist()}, shape={peep_df.shape}")
    
    if plateau_df.empty or peep_df.empty:
        return ICUTable(
            data=pd.DataFrame(columns=['stay_id', 'charttime', 'driving_pres']),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='driving_pres'
        )
    
    # Get database name
    database = None
    if hasattr(ctx, 'data_source') and ctx.data_source and hasattr(ctx.data_source, 'config'):
        database = getattr(ctx.data_source.config, 'name', None)
    
    # Call the driving_pressure function
    pip_df = tables.get('pip')
    pip_df = getattr(pip_df, 'data', pip_df)
    result = driving_pressure(
        plateau_pres=plateau_df,
        peep=peep_df,
        match_win=pd.Timedelta(hours=1),
        database=database,
        pip=pip_df,
    )
    
    if result.empty:
        return ICUTable(
            data=pd.DataFrame(columns=['stay_id', 'charttime', 'driving_pres']),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='driving_pres'
        )
    
    # Detect ID and time columns
    id_col = 'stay_id'
    for col in ['stay_id', 'icustay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID']:
        if col in result.columns:
            id_col = col
            break
    
    time_col = 'charttime'
    for col in ['charttime', 'measuredat', 'measuredat_minutes', 'observationoffset', 'datetime', 'registeredat']:
        if col in result.columns:
            time_col = col
            break
    
    return ICUTable(
        data=result,
        id_columns=[id_col],
        index_column=time_col,
        value_column='driving_pres'
    )


def _callback_driving_pressure_controlled(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Driving pressure kept only under controlled (passive) ventilation.

    driving pressure = plateau − PEEP is physiologically interpretable only when the
    breath is machine-controlled: under spontaneous / SIMV / assisted modes the airway
    "plateau" is not an alveolar plateau, so the value there is a mode artifact. This
    concept computes the ordinary driving pressure, then keeps it only where the
    harmonised `vent_breath_seq` is 'controlled', NaN elsewhere.

    Ventilator mode is a persisting STATE, not an instantaneous measurement, so the mode
    is forward-filled (LOCF) within each stay before being aligned to the driving-pressure
    rows. A same-hour join loses almost everything where mode is charted sparsely
    (verified: MIMIC-IV 0% same-hour vs 92% after LOCF).
    """
    if "_driving_pressure_align" in ctx.kwargs:
        from ..datasource import FilterOp, FilterSpec
        from .fio2_set import _read_settings_input

        source, key = ctx.data_source, ctx.concept_name
        stay = source.config.id_configs["icustay"].id
        time = "charttime"
        keys = [stay, time]
        plateau, peep, pip = 224696, 220339, 224695
        mode_items = (223849, 229314, 227577)
        hour = pd.Timedelta(hours=1)
        types = {stay: "int64", time: "float64", key: "float64"}
        empty = ICUTable(pd.DataFrame(columns=types).astype(types), [stay], time, key)
        filters = [FilterSpec("itemid", FilterOp.IN, (plateau, peep, pip, *mode_items))]
        if ctx.patient_ids is not None:
            ids = ctx.resolver._expand_patient_ids(ctx.patient_ids, stay, source, False)
            selected = ids.get(stay, []) if ids else []
            if len(selected) == 0:
                return empty
            filters.append(FilterSpec(stay, FilterOp.IN, selected))
        columns = [*keys, "itemid", "value", "valuenum", "valueuom"]
        chart = _read_settings_input(source, "chartevents", columns, filters)
        if chart is None or chart.empty:
            return empty
        chart[time] = pd.to_datetime(chart[time], errors="coerce")
        chart = chart.dropna(subset=keys).reset_index(drop=True)

        is_mode = chart.itemid.isin(mode_items)
        modes = chart.loc[is_mode, keys].copy()
        mode_map = _load_vent_mode_map()["miiv"]
        labels = chart.loc[is_mode, "value"].astype("string").str.strip()
        special = chart.loc[is_mode, "itemid"].eq(227577)
        modes["mode"] = ""
        for mask, mapping in ((special, "map_227577"), (~special, "map")):
            allowed = [
                k for k, v in mode_map[mapping].items() if v.get("seq") == "controlled"
            ]
            accepted = mask & labels.isin(allowed)
            modes.loc[accepted[accepted].index, "mode"] = labels[
                accepted[accepted].index
            ]
        modes = modes.groupby(keys)["mode"].agg(["min", "max"]).reset_index()
        modes["mode"] = modes["min"].where(modes["min"].eq(modes["max"]), "")
        stay_modes = modes.groupby(stay)
        changed = modes["mode"].ne(stay_modes["mode"].shift(fill_value=""))
        modes["episode"] = (changed | stay_modes[time].diff().gt(hour)).cumsum()

        pressure = chart.loc[~is_mode].copy()
        values = pd.to_numeric(pressure.valuenum, errors="coerce")
        units = pressure.valueuom.astype("string").fillna("").str.lower()
        units = units.str.replace(" ", "")
        values = values.where(units.ne("mbar"), values * 1.019716)
        valid = (pressure.itemid.ne(plateau) | values.between(1, 100)) & units.isin(
            ("", "cmh2o", "cmh₂o", "mbar")
        )
        pressure["value"] = values.where(valid)
        bounds = pressure.groupby([*keys, "itemid"])["value"].agg(["min", "max"])
        values = bounds["min"].where(bounds["min"].eq(bounds["max"]))
        conflicts = bounds["min"].notna() & bounds["min"].ne(bounds["max"])
        conflicts = conflicts.unstack("itemid", fill_value=False).reindex(
            columns=[peep, pip], fill_value=False
        )
        pressure = values.unstack("itemid").reindex(columns=[plateau, peep, pip])
        pressure = pressure.join(conflicts.add_suffix("_conflict")).reset_index()
        pressure = pressure.sort_values(time)
        modes = modes[[*keys, "mode", "episode"]].sort_values(time)
        paired = pd.merge_asof(pressure, modes, by=stay, on=time, tolerance=hour)
        paired = paired.loc[paired["mode"].fillna("").ne("")].copy()
        for component, limit in ((peep, 40), (pip, 100)):
            conflict = paired[f"{component}_conflict"]
            carry_group = conflict.groupby(paired.episode).cumsum()
            observed = paired[[component, time]].where(
                paired[component].between(0, limit)
            )
            previous = observed.groupby([paired.episode, carry_group]).ffill()
            fresh = paired[time].sub(previous[time]).le(hour)
            paired[component] = previous[component].where(fresh)

        difference = paired[plateau].sub(paired[peep])
        pip_ok = paired[pip].isna() | paired[plateau].le(paired[pip] + 1)
        conflict_free = ~(paired[f"{peep}_conflict"] | paired[f"{pip}_conflict"])
        valid = difference.gt(0) & difference.le(60) & pip_ok & conflict_free
        result = paired.loc[valid, keys].assign(**{key: difference[valid]})
        if result.empty:
            return empty
        if ctx.kwargs["_driving_pressure_align"]:
            pre = ctx.resolver._pre_admission_hours_from_kwargs(ctx.kwargs)
            result = ctx.resolver._align_time_to_admission(
                result,
                source,
                [stay],
                time,
                pre_admission_hours=pre,
            )
            result[time] = np.floor(result[time])
        else:
            result[time] = result[time].dt.floor("h")
        result = result.groupby(keys, as_index=False)[key].max()
        return ICUTable(result, [stay], time, key)

    def _df(t):
        if t is None:
            return None
        d = t.data if hasattr(t, "data") else (t.to_dataframe() if hasattr(t, "to_dataframe") else t)
        return d.data if hasattr(d, "data") else d

    plateau_df, peep_df, seq_df = _df(tables.get("plateau_pres")), _df(tables.get("peep")), _df(tables.get("vent_breath_seq"))
    pip_df = _df(tables.get("pip"))

    def _empty():
        return ICUTable(
            data=pd.DataFrame(columns=["stay_id", "charttime", "driving_pres_controlled"]),
            id_columns=["stay_id"], index_column="charttime", value_column="driving_pres_controlled")

    if plateau_df is None or peep_df is None or plateau_df.empty or peep_df.empty:
        return _empty()

    from easyicu.callbacks import driving_pressure
    database = None
    if hasattr(ctx, "data_source") and ctx.data_source and hasattr(ctx.data_source, "config"):
        database = getattr(ctx.data_source.config, "name", None)
    dp = driving_pressure(plateau_pres=plateau_df, peep=peep_df,
                          match_win=pd.Timedelta(hours=1), database=database, pip=pip_df)
    if dp is None or dp.empty:
        return _empty()

    id_col = next((c for c in ["stay_id", "icustay_id", "patientunitstayid", "admissionid", "patientid", "CaseID"]
                   if c in dp.columns), "stay_id")
    time_col = next((c for c in ["charttime", "measuredat", "measuredat_minutes", "observationoffset", "datetime", "registeredat"]
                     if c in dp.columns), "charttime")

    # If no mode data, the concept is undefined -> emit nothing (honest missing).
    if seq_df is None or seq_df.empty or "vent_breath_seq" not in seq_df.columns:
        return _empty()
    s_id = next((c for c in [id_col] + ["stay_id", "patientunitstayid", "admissionid", "patientid", "CaseID"]
                 if c in seq_df.columns), None)
    s_time = next((c for c in [time_col] + ["charttime", "measuredat", "measuredat_minutes", "observationoffset", "datetime"]
                   if c in seq_df.columns), None)
    if s_id is None or s_time is None:
        return _empty()

    dp = dp.copy()
    dp["_row"] = np.arange(len(dp))
    left = dp[[id_col, time_col, "_row"]].rename(columns={id_col: "_id", time_col: "_t"})
    left["_kind"] = "dp"
    right = seq_df[[s_id, s_time, "vent_breath_seq"]].rename(columns={s_id: "_id", s_time: "_t"})
    right["_kind"] = "mode"
    right["_row"] = -1
    both = pd.concat([left, right], ignore_index=True, sort=False)
    both["_t"] = pd.to_numeric(both["_t"], errors="coerce")
    both["_krank"] = (both["_kind"] == "dp").astype(int)  # mode sorts before dp at equal time
    both = both.sort_values(["_id", "_t", "_krank"], kind="mergesort")
    both["_state"] = both.groupby("_id")["vent_breath_seq"].ffill()
    state = both.loc[both["_kind"] == "dp", ["_row", "_state"]]
    dp = dp.merge(state, on="_row", how="left").drop(columns=["_row"])

    dp["driving_pres_controlled"] = dp["driving_pres"].where(dp["_state"].eq("controlled"))
    out = dp.dropna(subset=["driving_pres_controlled"])[[id_col, time_col, "driving_pres_controlled"]]
    if out.empty:
        return _empty()
    return ICUTable(data=out.reset_index(drop=True), id_columns=[id_col],
                    index_column=time_col, value_column="driving_pres_controlled")


def _callback_kdigo_aki(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Build public-reference and source-native AKI layers for renal export."""
    from easyicu.scores.aki_profiles import (
        build_renal_aki_bundle,
        load_native_case_labels,
        rrt_modalities_complete,
        rrt_sources_resolved,
    )
    from easyicu.scores.kdigo_aki import (
        detect_id_col,
        detect_time_col,
        kdigo_component_sources,
    )
    
    # Extract DataFrames from tables
    crea_tbl = tables.get('kdigo_creatinine_input')
    urine_tbl = tables.get('kdigo_urine_input')
    weight_tbl = tables.get('weight')
    rrt_tbl = tables.get('acute_rrt_input')
    crrt_tbl = tables.get('crrt_mode_input')
    
    # Convert to DataFrames
    def to_df(tbl):
        if tbl is None:
            return None
        if hasattr(tbl, 'to_dataframe'):
            return tbl.to_dataframe()
        if hasattr(tbl, 'data'):
            return tbl.data
        return tbl
    
    crea_df = to_df(crea_tbl)
    urine_df = to_df(urine_tbl)
    weight_df = to_df(weight_tbl)
    rrt_df = to_df(rrt_tbl)
    crrt_df = to_df(crrt_tbl)

    def rename_value(frame, source_name, target_name):
        if frame is None or target_name in frame.columns:
            return frame
        if source_name in frame.columns:
            return frame.rename(columns={source_name: target_name})
        return frame

    crea_df = rename_value(crea_df, 'kdigo_creatinine_input', 'crea')
    urine_df = rename_value(urine_df, 'kdigo_urine_input', 'urine')
    rrt_df = rename_value(rrt_df, 'acute_rrt_input', 'rrt')
    crrt_df = rename_value(crrt_df, 'crrt_mode_input', 'rrt')

    component_frames = (crea_df, urine_df, rrt_df)
    if not any(
        isinstance(frame, pd.DataFrame) and not frame.empty
        for frame in component_frames
    ):
        return ICUTable(
            data=pd.DataFrame(
                columns=['stay_id', 'charttime', 'aki_stage_reference']
            ),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='aki_stage_reference'
        )

    # Detect ID and time columns using the same helpers as kdigo_aki.py
    anchor = next(
        frame
        for frame in component_frames
        if isinstance(frame, pd.DataFrame) and not frame.empty
    )
    id_col = detect_id_col(anchor) or 'stay_id'
    time_col = detect_time_col(anchor) or 'charttime'
    if urine_df is not None and time_col not in urine_df:
        # HiRID pooled labs and urine can carry different clock column names;
        # both are already ICU-relative hours at the concept boundary.
        urine_time = detect_time_col(urine_df)
        if urine_time is not None:
            urine_df = urine_df.rename(columns={urine_time: time_col})
    database = getattr(
        getattr(ctx.data_source, "config", None), "name", ""
    )

    result = build_renal_aki_bundle(
        database=database,
        crea_df=crea_df,
        urine_df=urine_df,
        weight_df=weight_df,
        rrt_df=rrt_df,
        crrt_df=crrt_df,
        id_col=id_col,
        time_col=time_col,
        urine_source_is_rate=(
            getattr(
                getattr(ctx.data_source, "config", None),
                "name",
                "",
            )
            == "hirid"
        ),
        interval=ctx.interval or pd.Timedelta(hours=1),
        time_unit="hours",
        # The same receipt as the export loader: a resolved RRT concept is a
        # searched negative only where the mapping covers every modality and
        # every defined source table is present on this source.
        rrt_source_complete=(
            'acute_rrt_input' in tables
            and rrt_modalities_complete(database)
            and rrt_sources_resolved(ctx.data_source)
        ),
        native_case_labels=load_native_case_labels(
            database,
            getattr(ctx.data_source, "base_path", None),
            patient_ids=_normalize_patient_ids(ctx.patient_ids, id_col),
        ),
        # Source-level, not batch-level: which component sources this
        # installation provides decides source_absent vs patient_data_absent.
        component_sources=kdigo_component_sources(ctx.data_source),
    )
    
    if result.empty:
        return ICUTable(
            data=pd.DataFrame(
                columns=[id_col, time_col, 'aki_stage_reference']
            ),
            id_columns=[id_col],
            index_column=time_col,
            value_column='aki_stage_reference'
        )

    return ICUTable(
        data=result,
        id_columns=[id_col],
        index_column=time_col,
        value_column='aki_stage_reference'
    )


def _callback_kdigo_input_alias(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
    source_name: str,
) -> ICUTable:
    """Expose a general concept through a phenotype-specific contract name."""

    source = tables.get(source_name)
    if source is None:
        return ICUTable(
            data=pd.DataFrame(columns=[ctx.concept_name]),
            id_columns=[],
            index_column=None,
            value_column=ctx.concept_name,
        )
    frame = source.data.copy()
    value_col = source.value_column or source_name
    if value_col in frame.columns:
        frame = frame.rename(columns={value_col: ctx.concept_name})
    elif source_name in frame.columns:
        frame = frame.rename(columns={source_name: ctx.concept_name})
    return ICUTable(
        data=frame,
        id_columns=list(source.id_columns),
        index_column=source.index_column,
        value_column=ctx.concept_name,
    )


def _callback_kdigo_creatinine(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate KDIGO AKI creatinine-based staging.
    
    Args:
        tables: Dictionary containing 'crea' table
        ctx: Callback context
        
    Returns:
        ICUTable with aki_stage_creat column (0-3)
    """
    from easyicu.scores.kdigo_aki import kdigo_creatinine
    
    crea_tbl = tables.get('kdigo_creatinine_input')
    if crea_tbl is None:
        return ICUTable(
            data=pd.DataFrame(columns=['stay_id', 'charttime', 'aki_stage_creat']),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='aki_stage_creat'
        )
    
    if hasattr(crea_tbl, 'to_dataframe'):
        crea_df = crea_tbl.to_dataframe()
    elif hasattr(crea_tbl, 'data'):
        crea_df = crea_tbl.data
    else:
        crea_df = crea_tbl

    if 'crea' not in crea_df.columns and 'kdigo_creatinine_input' in crea_df.columns:
        crea_df = crea_df.rename(columns={'kdigo_creatinine_input': 'crea'})
    
    if crea_df.empty:
        return ICUTable(
            data=pd.DataFrame(columns=['stay_id', 'charttime', 'aki_stage_creat']),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='aki_stage_creat'
        )
    
    # Detect ID and time columns
    id_col = 'stay_id'
    for col in ['stay_id', 'icustay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID']:
        if col in crea_df.columns:
            id_col = col
            break
    
    time_col = 'charttime'
    for col in ['charttime', 'measuredat', 'measuredat_minutes', 'observationoffset', 'datetime', 'registeredat', 'Offset', 'offset']:
        if col in crea_df.columns:
            time_col = col
            break
    
    result = kdigo_creatinine(
        crea_df, id_col=id_col, time_col=time_col, time_unit="hours"
    )
    
    return ICUTable(
        data=result,
        id_columns=[id_col],
        index_column=time_col,
        value_column='aki_stage_creat'
    )


def _callback_kdigo_uo(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Calculate KDIGO AKI urine output-based staging.
    
    Args:
        tables: Dictionary containing 'kdigo_urine_input' and 'weight' tables
        ctx: Callback context
        
    Returns:
        ICUTable with aki_stage_uo column (0-3)
    """
    from easyicu.scores.kdigo_aki import kdigo_uo
    
    urine_tbl = tables.get('kdigo_urine_input')
    weight_tbl = tables.get('weight')
    
    if urine_tbl is None:
        return ICUTable(
            data=pd.DataFrame(columns=['stay_id', 'charttime', 'aki_stage_uo']),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='aki_stage_uo'
        )
    
    def to_df(tbl):
        if tbl is None:
            return None
        if hasattr(tbl, 'to_dataframe'):
            return tbl.to_dataframe()
        if hasattr(tbl, 'data'):
            return tbl.data
        return tbl
    
    urine_df = to_df(urine_tbl)
    weight_df = to_df(weight_tbl)

    if (
        urine_df is not None
        and 'urine' not in urine_df.columns
        and 'kdigo_urine_input' in urine_df.columns
    ):
        urine_df = urine_df.rename(columns={'kdigo_urine_input': 'urine'})
    
    if urine_df is None or urine_df.empty:
        return ICUTable(
            data=pd.DataFrame(columns=['stay_id', 'charttime', 'aki_stage_uo']),
            id_columns=['stay_id'],
            index_column='charttime',
            value_column='aki_stage_uo'
        )
    
    # Detect ID and time columns
    id_col = 'stay_id'
    for col in ['stay_id', 'icustay_id', 'patientunitstayid', 'admissionid', 'patientid', 'CaseID']:
        if col in urine_df.columns:
            id_col = col
            break
    
    time_col = 'charttime'
    for col in ['charttime', 'measuredat', 'measuredat_minutes', 'observationoffset', 'datetime', 'registeredat', 'intakeoutputoffset', 'intakeoutputentryoffset', 'Offset', 'offset']:
        if col in urine_df.columns:
            time_col = col
            break
    
    result = kdigo_uo(
        urine_df,
        weight_df,
        id_col=id_col,
        time_col=time_col,
        source_is_rate=(
            getattr(
                getattr(ctx.data_source, "config", None),
                "name",
                "",
            )
            == "hirid"
        ),
        interval=ctx.interval or pd.Timedelta(hours=1),
        time_unit="hours",
    )
    
    return ICUTable(
        data=result,
        id_columns=[id_col],
        index_column=time_col,
        value_column='aki_stage_uo'
    )


def _callback_simple_passthrough(
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
    concept_name: str,
) -> ICUTable:
    """Simple passthrough callback for concepts that just need to load from source.
    
    Some concepts like tco2 and ca have a concept-level callback defined in the
    dictionary but don't require any special aggregation - they just load directly
    from the source table. This callback handles those cases.
    
    Args:
        tables: Dictionary of loaded tables (should be empty when callback is called)
        ctx: Callback context
        concept_name: Name of the concept to load
        
    Returns:
        The loaded concept data
    """
    # Load the concept normally through the resolver
    from . import ConceptResolver
    
    resolver = ctx.resolver if ctx.resolver else ConceptResolver()
    
    # Load the concept without the callback to avoid infinite recursion
    # merge=False returns a dict of {concept_name: ICUTable}
    result_dict = resolver.load_concepts(
        [concept_name],
        data_source=ctx.data_source,
        interval=ctx.interval,
        patient_ids=ctx.patient_ids,
        merge=False,  # Don't merge, return dict
        _bypass_callback=True,  # Special flag to skip callback
    )
    
    # Return the ICUTable for this concept
    return result_dict[concept_name]


def _callback_fluid_balance_admitted(
    tables: Dict[str, "ICUTable"],
    ctx: "ConceptCallbackContext",
) -> "ICUTable":
    """Compute cumulative fluid balance = cumulative_input_mL - cumulative_urine_mL.

    Phase A implementation (approved defaults):
      - Input: all inputevents rows where amountuom == 'mL', summed per hour.
      - Output: urine concept (already loaded as dependency).
      - Result: cumulative(input) - cumulative(urine) per stay.

    This callback directly loads inputevents from the data source because the
    standard concept-dict pattern doesn't support unit-based row filtering.
    """
    import numpy as np

    # Get urine data from dependencies
    urine_tbl = tables.get("urine")
    if urine_tbl is None or urine_tbl.data.empty:
        # Return empty with correct schema
        empty_cols = ["stay_id", "charttime", "fluid_balance_admitted"]
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=["stay_id"],
            index_column="charttime",
            value_column="fluid_balance_admitted",
        )

    urine_df = urine_tbl.data.copy()
    id_col = urine_tbl.id_columns[0] if urine_tbl.id_columns else "stay_id"
    time_col = urine_tbl.index_column or "charttime"
    urine_val_col = "urine" if "urine" in urine_df.columns else urine_tbl.value_column

    # Load total input (mL-valued rows) directly from data source
    data_source = ctx.data_source

    try:
        # Determine database type
        db_name = ""
        if hasattr(data_source, "config") and hasattr(data_source.config, "name"):
            db_name = data_source.config.name.lower()

        # Choose table and unit filter based on database
        if db_name in ("miiv", "mimic"):
            table_name = "inputevents" if db_name == "miiv" else "inputevents_mv"
            unit_col = "amountuom"
            unit_value = "mL" if db_name == "miiv" else "ml"
            amount_col = "amount"
        else:
            # Other databases not yet supported for fluid balance
            empty_cols = [id_col, time_col, "fluid_balance_admitted"]
            return _as_icutbl(
                pd.DataFrame(columns=empty_cols),
                id_columns=[id_col],
                index_column=time_col,
                value_column="fluid_balance_admitted",
            )

        # Load inputevents with amount and unit columns
        from ..datasource import FilterSpec, FilterOp
        from .callback_apply import _drop_excluded_statuses
        from .schema import ConceptSource

        # Get patient IDs from urine data
        stay_ids = urine_df[id_col].unique().tolist()

        input_df = data_source.load_table(
            table_name,
            columns=[id_col, "starttime", amount_col, unit_col, "statusdescription"],
            filters=[
                FilterSpec(column=id_col, op=FilterOp.IN, value=stay_ids),
            ],
        )

        # Extract DataFrame from ICUTable if needed
        if hasattr(input_df, "data"):
            input_df = input_df.data

        if input_df is None or input_df.empty:
            empty_cols = [id_col, time_col, "fluid_balance_admitted"]
            return _as_icutbl(
                pd.DataFrame(columns=empty_cols),
                id_columns=[id_col],
                index_column=time_col,
                value_column="fluid_balance_admitted",
            )

        # Filter to mL-valued rows only (approved default: stance A)
        input_df = _drop_excluded_statuses(input_df, ConceptSource(params={
            "excluded_statuses": ["Rewritten"], "status_var": "statusdescription",
        }))
        input_df = input_df[input_df[unit_col].astype(str).str.strip().str.lower() == unit_value.lower()].copy()
        input_df[amount_col] = pd.to_numeric(input_df[amount_col], errors="coerce")
        input_df = input_df.dropna(subset=[amount_col])

        if input_df.empty:
            empty_cols = [id_col, time_col, "fluid_balance_admitted"]
            return _as_icutbl(
                pd.DataFrame(columns=empty_cols),
                id_columns=[id_col],
                index_column=time_col,
                value_column="fluid_balance_admitted",
            )

        # Convert starttime to hours (same as urine's time column)
        time_input_col = "starttime"
        if pd.api.types.is_numeric_dtype(input_df[time_input_col]):
            input_df["_hour"] = np.floor(input_df[time_input_col]).astype(int)
        else:
            # datetime → relative hours would need intime; for now use numeric
            input_df["_hour"] = pd.to_numeric(input_df[time_input_col], errors="coerce")
            input_df["_hour"] = np.floor(input_df["_hour"]).astype(int)

        # Sum input per (stay, hour)
        input_hourly = exact_groupby_agg(
            input_df, [id_col, "_hour"], {amount_col: "sum"}, sort=True
        ).rename(columns={"_hour": time_col, amount_col: "input_ml"})

        # Prepare urine hourly
        urine_df[urine_val_col] = pd.to_numeric(urine_df[urine_val_col], errors="coerce").fillna(0)
        urine_df[time_col] = pd.to_numeric(urine_df[time_col], errors="coerce")
        urine_df["_hour"] = np.floor(urine_df[time_col]).astype(int)
        urine_hourly = exact_groupby_agg(
            urine_df, [id_col, "_hour"], {urine_val_col: "sum"}, sort=True
        ).rename(columns={"_hour": time_col, urine_val_col: "urine_ml"})

        # Merge input and urine on (stay, hour) — outer join
        merged = pd.merge(input_hourly, urine_hourly, on=[id_col, time_col], how="outer")
        merged["input_ml"] = merged["input_ml"].fillna(0)
        merged["urine_ml"] = merged["urine_ml"].fillna(0)
        merged = merged.sort_values([id_col, time_col])

        # Compute cumulative balance per stay
        merged["cum_input"] = merged.groupby(id_col)["input_ml"].cumsum()
        merged["cum_urine"] = merged.groupby(id_col)["urine_ml"].cumsum()
        merged["fluid_balance_admitted"] = merged["cum_input"] - merged["cum_urine"]

        result = merged[[id_col, time_col, "fluid_balance_admitted"]].copy()

        return _as_icutbl(
            result,
            id_columns=[id_col],
            index_column=time_col,
            value_column="fluid_balance_admitted",
        )

    except TYPED_VALUE_FAILURES:
        raise
    except Exception as e:
        logger.warning(f"fluid_balance_admitted callback failed: {e}")
        empty_cols = [id_col, time_col, "fluid_balance_admitted"]
        return _as_icutbl(
            pd.DataFrame(columns=empty_cols),
            id_columns=[id_col],
            index_column=time_col,
            value_column="fluid_balance_admitted",
        )


def _callback_fluid_balance_hourly(
    tables: Dict[str, "ICUTable"],
    ctx: "ConceptCallbackContext",
) -> "ICUTable":
    """Compute hourly fluid balance = total_input_ml - urine - other_output_ml.

    All dependencies go through the standard loading pipeline, so their time
    columns are already aligned to relative hours. This callback merges them on
    (id, time) and subtracts. Non-urine output (drains, gastric, stool) is zero
    in an hour without a charted entry; a database without non-urine output
    sources subtracts urine only (2026-11-04 audit round 3).
    """
    input_tbl = tables.get("total_input_ml")
    urine_tbl = tables.get("urine")
    other_tbl = tables.get("other_output_ml")

    # Determine schema from whichever table is available
    ref_tbl = input_tbl or urine_tbl
    if ref_tbl is None:
        return _as_icutbl(
            pd.DataFrame(columns=["stay_id", "charttime", "fluid_balance"]),
            id_columns=["stay_id"],
            index_column="charttime",
            value_column="fluid_balance",
        )

    # ── Integrity guard (2026-07-17) ───────────────────────────────────
    # fluid_balance = total_input_ml − urine. If a database has NO total_input_ml
    # source (input_tbl None/empty), the downstream .fillna(0) on the input side
    # silently yields fluid_balance = 0 − urine = −urine — a fabricated "balance"
    # that is really negated urine (max 0, never positive). This masked the
    # HiRID/SIC intake gaps. Refuse: return EMPTY (a visible gap) rather than an
    # artifact, and warn.
    def _tbl_missing(_t):
        return (_t is None) or (getattr(_t, "data", None) is None) or _t.data.empty

    # Symmetric: a balance needs BOTH sides. urine missing -> input - 0 = +input
    # (the mirror artifact of input missing -> 0 - urine = -urine). Refuse both.
    empty_urine = _tbl_missing(urine_tbl)
    if _tbl_missing(input_tbl) or (
        empty_urine and not ctx.kwargs.get("_evaluated_empty_urine")
    ):
        import logging as _logging
        _gid = ref_tbl.id_columns[0] if ref_tbl.id_columns else "stay_id"
        _logging.getLogger("easyicu.concept").warning(
            "fluid_balance: total_input_ml absent/empty for this database — "
            "returning EMPTY (refusing to emit the −urine artifact)."
        )
        return _as_icutbl(
            pd.DataFrame(columns=[_gid, "charttime", "fluid_balance"]),
            id_columns=[_gid],
            index_column="charttime",
            value_column="fluid_balance",
        )

    id_col = ref_tbl.id_columns[0] if ref_tbl.id_columns else "stay_id"
    declared_time_col = ref_tbl.index_column or "charttime"

    # Detect actual time column in the DataFrame (may differ from declared)
    def detect_time_col(df, declared):
        if declared in df.columns:
            return declared
        # Common time-column candidates after pipeline normalization
        for candidate in ("charttime", "starttime", "start", "time", "measuredat",
                          "givenat", "Offset", "datetime"):
            if candidate in df.columns:
                return candidate
        return declared

    # Extract DataFrames
    def to_df(tbl, val_name):
        if tbl is None or tbl.data.empty:
            return pd.DataFrame(columns=[id_col, "charttime", val_name])
        df = tbl.data.copy()
        # Detect time column from this specific DataFrame
        if "charttime" in df.columns:
            pass  # already canonical
        else:
            # FIX 2026-07-17: prefer THIS table's OWN declared index column. Using the
            # reference table's `declared_time_col` silently failed whenever the two
            # dependencies carry different native time columns (eICU: total_input_ml ->
            # "charttime" but urine -> "intakeoutputoffset"), making to_df() return an
            # EMPTY frame for urine -> urine_ml filled 0 -> fluid_balance = input - 0
            # = input (a fabricated "balance" with no negatives). Also extend the
            # fallback list with the db-native offset columns.
            _own_time = getattr(tbl, "index_column", None)
            for candidate in (_own_time, declared_time_col, "starttime", "start", "time",
                              "measuredat", "measuredat_minutes", "givenat", "datetime",
                              "intakeoutputoffset", "labresultoffset", "observationoffset",
                              "nursingchartoffset", "respchartoffset", "infusionoffset",
                              "Offset", "offset"):
                if candidate and candidate in df.columns:
                    df = df.rename(columns={candidate: "charttime"})
                    break
        # Rename value column
        vc = tbl.value_column or val_name
        if vc in df.columns and vc != val_name:
            df = df.rename(columns={vc: val_name})
        elif val_name not in df.columns:
            # Try to find the value column
            non_meta = [c for c in df.columns if c not in [id_col, "charttime"]]
            if non_meta:
                df = df.rename(columns={non_meta[0]: val_name})
        # Defensive: if still missing required columns, return empty
        if "charttime" not in df.columns or val_name not in df.columns:
            return pd.DataFrame(columns=[id_col, "charttime", val_name])
        return df[[id_col, "charttime", val_name]].copy()

    input_df = to_df(input_tbl, "input_ml")
    urine_df = (
        input_df[[id_col, "charttime"]].iloc[:0].assign(urine_ml=0.0)
        if empty_urine
        else to_df(urine_tbl, "urine_ml")
    )
    other_df = to_df(other_tbl, "other_ml")
    time_col = "charttime"  # canonical post-rename

    # Ensure numeric
    input_df["input_ml"] = pd.to_numeric(input_df["input_ml"], errors="coerce")
    urine_df["urine_ml"] = pd.to_numeric(urine_df["urine_ml"], errors="coerce").fillna(0)
    other_df["other_ml"] = pd.to_numeric(other_df["other_ml"], errors="coerce").fillna(0)

    # The table-level guard above is not enough when one database mixes
    # charting systems (MIMIC-III CareVue + MetaVision): a stay whose intake
    # was never captured would still get 0 − urine. Missing intake hours are
    # zero only inside a stay that has intake evidence; a stay without any
    # recorded input gets no balance at all.
    input_df = input_df.loc[input_df["input_ml"].notna()]
    stays_with_input = pd.Index(input_df[id_col].unique())
    urine_df = urine_df.loc[urine_df[id_col].isin(stays_with_input)]
    other_df = other_df.loc[other_df[id_col].isin(stays_with_input)]

    # Merge on (id, time) — outer join
    merged = pd.merge(input_df, urine_df, on=[id_col, time_col], how="outer")
    merged = pd.merge(merged, other_df, on=[id_col, time_col], how="outer")
    merged["input_ml"] = merged["input_ml"].fillna(0)
    merged["urine_ml"] = merged["urine_ml"].fillna(0)
    merged["other_ml"] = merged["other_ml"].fillna(0)

    # Hourly balance = input - output
    merged["fluid_balance"] = merged["input_ml"] - merged["urine_ml"] - merged["other_ml"]
    merged = merged.sort_values([id_col, time_col])

    result = merged[[id_col, time_col, "fluid_balance"]].copy()

    return _as_icutbl(
        result,
        id_columns=[id_col],
        index_column=time_col,
        value_column="fluid_balance",
    )


def _callback_fluid_balance_cumulative(
    tables: Dict[str, "ICUTable"],
    ctx: "ConceptCallbackContext",
) -> "ICUTable":
    """Cumulative fluid balance since ICU admission (hour zero).

    Native exports may retain observations up to 24 hours before admission.
    Those rows can remain useful point measurements, but they must not become a
    hidden offset in a variable described as cumulative *since admission*.
    """
    fb_tbl = tables.get("fluid_balance")
    if fb_tbl is None or fb_tbl.data.empty:
        return _as_icutbl(
            pd.DataFrame(columns=["stay_id", "charttime", "fluid_balance_cumulative"]),
            id_columns=["stay_id"],
            index_column="charttime",
            value_column="fluid_balance_cumulative",
        )

    df = fb_tbl.data.copy()
    id_col = fb_tbl.id_columns[0] if fb_tbl.id_columns else "stay_id"
    declared_time_col = fb_tbl.index_column or "charttime"
    val_col = fb_tbl.value_column or "fluid_balance"

    # Detect time col from actual DataFrame
    if declared_time_col not in df.columns:
        for candidate in ("charttime", "starttime", "start", "time"):
            if candidate in df.columns:
                df = df.rename(columns={candidate: "charttime"})
                break
    elif declared_time_col != "charttime":
        df = df.rename(columns={declared_time_col: "charttime"})
    time_col = "charttime"

    if val_col not in df.columns:
        # Fallback to first non-meta column
        non_meta = [c for c in df.columns if c not in [id_col, time_col]]
        if non_meta:
            val_col = non_meta[0]

    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.loc[
        df[time_col].notna()
        & df[val_col].notna()
        & df[time_col].ge(0)
    ].copy()
    # Strict time order with a total tie-break: the running sum adds the same
    # terms in the same order whatever order the rows arrived in.
    df = df.sort_values([id_col, time_col, val_col], kind="mergesort")
    df["fluid_balance_cumulative"] = df.groupby(id_col)[val_col].cumsum()
    result = df[[id_col, time_col, "fluid_balance_cumulative"]].copy()

    return _as_icutbl(
        result,
        id_columns=[id_col],
        index_column=time_col,
        value_column="fluid_balance_cumulative",
    )


# --- Extended derived indices (Tier 1, 2026-06-22) --------------------------
# Pure row-wise derivations over primitives that are 6/6 across the supported
# databases. Each only combines existing concepts, so it is feasible wherever
# its components are -- no new source mapping, and it turns the idea-mining
# ``derived_concept`` hold into an executable concept. All follow the
# anion_gap idiom: inner-join components on (id[, time]), compute row-wise,
# drop inf/NaN, clamp to a permissive physiological window.
def _derive_rowwise(
    tables: Dict[str, "ICUTable"],
    ctx: "ConceptCallbackContext",
    *,
    value_name: str,
    compute,
    lo: float,
    hi: float,
) -> "ICUTable":
    merged, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="inner")
    keep = id_columns + ([index_column] if index_column else [])
    if merged.empty:
        empty = (
            merged[keep].copy()
            if all(c in merged.columns for c in keep)
            else pd.DataFrame(columns=keep)
        )
        empty[value_name] = pd.Series(dtype="float64")
        return _as_icutbl(
            empty,
            id_columns=id_columns,
            index_column=index_column,
            value_column=value_name,
        )
    out = merged[keep].copy()
    out[value_name] = compute(merged)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=[value_name])
    # The value is computed, so the window bounds are decimal thresholds on a
    # derived quantity: inclusive, decided with the helpers (lead-r13 delta2
    # THRESHOLD_MISSED; the same rule as the eGFR bounds).
    out = out[ge(out[value_name], lo) & le(out[value_name], hi)]
    return _as_icutbl(
        out.reset_index(drop=True),
        id_columns=id_columns,
        index_column=index_column,
        value_column=value_name,
    )


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    den = pd.to_numeric(den, errors="coerce")
    return pd.to_numeric(num, errors="coerce") / den.where(den > 0)


def _callback_shock_index(tables, ctx):
    """Shock index = heart rate / systolic blood pressure (>=0.9 = shock)."""
    return _derive_rowwise(
        tables, ctx, value_name="shock_index",
        compute=lambda m: _safe_div(m["hr"], m["sbp"]), lo=0.1, hi=3.0,
    )


def _callback_modified_shock_index(tables, ctx):
    """Modified shock index = heart rate / mean arterial pressure."""
    return _derive_rowwise(
        tables, ctx, value_name="modified_shock_index",
        compute=lambda m: _safe_div(m["hr"], m["map"]), lo=0.1, hi=4.0,
    )


def _callback_diastolic_shock_index(tables, ctx):
    """Diastolic shock index = heart rate / diastolic blood pressure."""
    return _derive_rowwise(
        tables, ctx, value_name="diastolic_shock_index",
        compute=lambda m: _safe_div(m["hr"], m["dbp"]), lo=0.1, hi=5.0,
    )


def _callback_bun_creatinine_ratio(tables, ctx):
    """BUN-to-creatinine ratio (mg/dL : mg/dL). Pre-renal azotemia marker."""
    return _derive_rowwise(
        tables, ctx, value_name="bun_creatinine_ratio",
        compute=lambda m: _safe_div(m["bun"], m["crea"]), lo=1.0, hi=120.0,
    )


def _callback_fractional_excretion(tables, ctx, spec):
    """FENa / FEUrea from a spot urine pair; the owner is fractional_excretion.py."""
    merged, id_columns, index_column = _merge_tables(tables, ctx=ctx, how="outer")
    lookback = (ctx.kwargs or {}).get("plasma_lookback", _FE.DEFAULT_PLASMA_LOOKBACK)
    if isinstance(lookback, (int, float)):
        lookback = pd.Timedelta(hours=lookback)
    out = _FE.fractional_excretion(
        merged, spec=spec, id_columns=id_columns, index_column=index_column,
        lookback=pd.Timedelta(lookback),
    )
    return _as_icutbl(
        out, id_columns=id_columns, index_column=index_column, value_column=spec.value_name,
    )


def _callback_nlr(tables, ctx):
    """Neutrophil-to-lymphocyte ratio (inflammation / stress marker)."""
    return _derive_rowwise(
        tables, ctx, value_name="nlr",
        compute=lambda m: _safe_div(m["neut"], m["lymph"]), lo=0.1, hi=200.0,
    )


def _callback_plr(tables, ctx):
    """Platelet-to-lymphocyte ratio = platelets / ABSOLUTE lymphocyte count.

    `lymph` is a percentage wherever it is mapped (the absolute AUMC 14258 is converted
    to % by the blood_cell_ratio callback; HiRID 24000480 is 62% zeros with a 0.2 G/l
    p99 and is not a lymphocyte count, so HiRID has no lymph), so the absolute
    count has to be reconstructed as lymph% * wbc / 100. plt and wbc share the same unit
    (K/uL == 10^9/L), so the ratio is dimensionless.
    """

    def f(m):
        lymph_abs = (
            pd.to_numeric(m["lymph"], errors="coerce")
            * pd.to_numeric(m["wbc"], errors="coerce")
            / 100.0
        )
        return _safe_div(m["plt"], lymph_abs)

    return _derive_rowwise(
        tables, ctx, value_name="plr", compute=f, lo=1.0, hi=2000.0,
    )


def _callback_corrected_calcium(tables, ctx):
    """Albumin-corrected calcium = Ca + 0.8 * (4 - albumin) [mg/dL, g/dL]."""

    def f(m):
        ca = pd.to_numeric(m["ca"], errors="coerce")
        alb = pd.to_numeric(m["alb"], errors="coerce")
        return ca + 0.8 * (4.0 - alb)

    return _derive_rowwise(
        tables, ctx, value_name="corrected_calcium", compute=f, lo=4.0, hi=16.0
    )


def _callback_oxygenation_index(tables, ctx):
    """Oxygenation index = (FiO2% * mean airway pressure) / PaO2 (higher worse)."""

    def f(m):
        fio2 = pd.to_numeric(m["fio2"], errors="coerce")
        # Normalise FiO2 to a percentage whether stored as fraction or percent.
        fio2_pct = np.where(fio2 <= 1.5, fio2 * 100.0, fio2)
        maw = pd.to_numeric(m["mean_airway_pres"], errors="coerce")
        po2 = pd.to_numeric(m["po2"], errors="coerce")
        return (fio2_pct * maw) / po2.where(po2 > 0)

    return _derive_rowwise(
        tables, ctx, value_name="oxygenation_index", compute=f, lo=0.5, hi=80.0
    )


def _callback_egfr(tables, ctx):
    """eGFR by the race-free CKD-EPI 2021 creatinine equation (mL/min/1.73m2).

    Creatinine is a time series but age/sex are id-level demographics, so a
    strict (id, time) inner join drops everything. Instead the id-level
    demographics are broadcast onto each creatinine row by id.
    """
    crea_t = tables.get("crea")
    age_t = tables.get("age")
    sex_t = tables.get("sex")
    if crea_t is None or age_t is None or sex_t is None:
        return _derive_rowwise(
            tables, ctx, value_name="egfr",
            compute=lambda m: pd.Series(np.nan, index=m.index), lo=1.0, hi=200.0,
        )
    base = crea_t.data.copy()
    id_cols = [c for c in crea_t.id_columns if c in base.columns]
    idx = crea_t.index_column

    def _broadcast(frame_tbl, value_col):
        df = frame_tbl.data
        if value_col not in df.columns:
            return None
        keys = [c for c in frame_tbl.id_columns if c in df.columns and c in id_cols]
        if not keys:
            # The ICU-stay id column can be named differently on the crea time
            # series and on the id-level demographics for the same database.
            # MIMIC-III labels it 'icustay_id' on labevents/chartevents (crea) but
            # 'stay_id' on the patients-derived age/sex concepts. Both are the single
            # ICU-stay identifier carrying identical values, so when each side has
            # exactly one id column, align by renaming rather than dropping every row.
            demo_ids = [c for c in frame_tbl.id_columns if c in df.columns]
            if len(demo_ids) == 1 and len(id_cols) == 1 and demo_ids[0] != id_cols[0]:
                df = df.rename(columns={demo_ids[0]: id_cols[0]})
                keys = [id_cols[0]]
            else:
                return None
        return df[keys + [value_col]].drop_duplicates(subset=keys), keys

    age_bc = _broadcast(age_t, "age")
    sex_bc = _broadcast(sex_t, "sex")
    if age_bc is None or sex_bc is None:
        empty = base[id_cols + ([idx] if idx else [])].iloc[0:0].copy()
        empty["egfr"] = pd.Series(dtype="float64")
        return _as_icutbl(empty, id_columns=id_cols, index_column=idx, value_column="egfr")
    base = base.merge(age_bc[0], on=age_bc[1], how="left")
    base = base.merge(sex_bc[0], on=sex_bc[1], how="left")

    crea = pd.to_numeric(base["crea"], errors="coerce")
    age = pd.to_numeric(base["age"], errors="coerce")
    sex = base["sex"].astype("string").str.strip().str.casefold()
    female = sex.isin(("f", "female"))
    valid_sex = female | sex.isin(("m", "male"))
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = crea / kappa
    egfr = (
        142.0
        * np.minimum(ratio, 1.0) ** alpha
        * np.maximum(ratio, 1.0) ** (-1.200)
        * (0.9938**age)
        * np.where(female, 1.012, 1.0)
    )
    keep = id_cols + ([idx] if idx else [])
    out = base[keep].copy()
    out["egfr"] = np.where(valid_sex, egfr, np.nan)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["egfr"])
    # eGFR is derived (CKD-EPI 2021), so its plausibility bounds are decimal
    # thresholds on a computed value: both inclusive, decided with the helpers
    # (lead-r13 delta2 THRESHOLD_MISSED).
    out = out[ge(out["egfr"], 1.0) & le(out["egfr"], 200.0)]
    return _as_icutbl(
        out.reset_index(drop=True), id_columns=id_cols, index_column=idx, value_column="egfr"
    )


def _callback_persistent_critical_illness(tables, ctx):
    """Binary outcome: ICU length of stay >= 10 days (persistent critical illness).

    The canonical operationalisation of persistent critical illness -- the point
    after which the acute illness no longer predicts mortality better than
    antecedent characteristics. ICU LOS is 6/6 across the supported databases.
    """
    return _derive_rowwise(
        tables, ctx, value_name="persistent_critical_illness",
        compute=lambda m: ge(pd.to_numeric(m["los_icu"], errors="coerce"), 10.0).astype(float),
        lo=0.0, hi=1.0,
    )


_VENT_MODE_MAP_CACHE = None


def _load_vent_mode_map():
    """Load and cache the cross-DB ventilator-mode harmonisation map."""
    global _VENT_MODE_MAP_CACHE
    if _VENT_MODE_MAP_CACHE is None:
        import json as _json
        from pathlib import Path as _Path
        _p = _Path(__file__).resolve().parents[1] / "data" / "vent_mode_map.json"
        with _p.open(encoding="utf-8") as _handle:
            _VENT_MODE_MAP_CACHE = _json.load(_handle)
    return _VENT_MODE_MAP_CACHE


def apply_vent_mode_frame(frame, value_column, db_name, axis, out_column):
    """Frame-level harmonisation of a native ventilator-mode column onto one axis.

    Called from concept/callback_apply.py for the vent_mode_control / vent_mode_seq
    source callbacks. axis is 'control' (feeds vent_mode) or 'seq' (feeds vent_breath_seq).
    Unlike a bare apply_map this (a) strips trailing whitespace -- AUMC charts 'PC '/'VC '
    with a trailing space and those are the two largest control modes; (b) drops any native
    string not in the map (NaN) rather than leaving an out-of-vocabulary level; (c) selects
    the per-DB submap; (d) routes MIMIC-IV BiPap itemid 227577 through its own submap.
    Returns the frame with `out_column` set and unmapped rows removed.
    """
    import pandas as _pd
    vm = _load_vent_mode_map()
    db_key = {"eicu_demo": "eicu", "mimic_demo": "mimic"}.get(db_name, db_name)
    submap = vm.get(db_key)
    if not frame.empty and (submap is None or value_column not in frame.columns):
        raise ValueError(
            f"vent_mode_map_unavailable: database={db_name!r} column={value_column!r}"
        )
    if submap is None or value_column not in frame.columns:
        frame = frame.copy()
        frame[out_column] = _pd.Series([None] * len(frame), index=frame.index, dtype=object)
        return frame.iloc[0:0]

    base_map = {k: v.get(axis) for k, v in submap.get("map", {}).items()}
    vals = frame[value_column]
    if submap.get("_by", "value") == "code":
        def _norm_code(x):
            try:
                return str(int(float(x)))
            except (TypeError, ValueError):
                return None
        keys = vals.map(_norm_code)
    else:
        keys = vals.astype(str).str.strip()
    mapped = keys.map(base_map)

    map227577 = submap.get("map_227577")
    if map227577 is not None and "itemid" in frame.columns:
        bipap_map = {k: v.get(axis) for k, v in map227577.items()}
        is_bipap = frame["itemid"].astype(str) == "227577"
        if is_bipap.any():
            bipap_vals = frame.loc[is_bipap, value_column].astype(str).str.strip().map(bipap_map)
            mapped = mapped.where(~is_bipap, bipap_vals)

    frame = frame.copy()
    frame[out_column] = mapped
    if db_key == "hirid" and axis == "control":
        # RU-06: the control target alone cannot identify a NIV interface.
        frame["vent_mode_interface"] = keys.map({key: mode.get("interface") for key, mode in submap["map"].items()})
    frame = frame.dropna(subset=[out_column]).reset_index(drop=True)
    if frame.empty:
        return frame

    # Resolve exact-time conflicts on the NATIVE label, before the two axes
    # are reduced independently by change_interval(first). Selecting the
    # alphabetically first derived value per axis can invent a combination
    # absent from every source row (e.g. CPPV + SIMV_ASB -> unspecified /
    # controlled). Both callbacks see the same native records and must choose
    # the same one. This tie-break is deterministic, not a clinical priority.
    id_column = next(
        (c for c in ("stay_id", "icustay_id", "admissionid", "patientunitstayid",
                     "patientid", "CaseID") if c in frame.columns),
        None,
    )
    time_column = next(
        (c for c in ("charttime", "measuredat", "datetime", "observationoffset",
                     "respchartoffset", "measuredat_minutes") if c in frame.columns),
        None,
    )
    if id_column is None or time_column is None:
        raise ValueError("ventilator-mode harmonisation requires a stay/time key")
    duplicate = frame.duplicated([id_column, time_column], keep=False)
    if not duplicate.any():
        return frame
    # Sort only the narrow conflicting subset; do not sort/copy the complete
    # raw table twice. Preserve all non-conflicting rows and exact timestamps.
    native_keys = keys.loc[mapped.notna()].reset_index(drop=True)
    order = frame.loc[duplicate, [id_column, time_column]].copy()
    order["_native_mode"] = native_keys.loc[duplicate].astype("string")
    sort_columns = [id_column, time_column, "_native_mode"]
    if "itemid" in frame.columns:
        order["_source_item"] = frame.loc[duplicate, "itemid"].astype("string")
        sort_columns.append("_source_item")
    selected = order.sort_values(sort_columns, kind="mergesort").drop_duplicates(
        [id_column, time_column], keep="first"
    ).index
    keep = ~duplicate
    keep.loc[selected] = True
    return frame.loc[keep].reset_index(drop=True)


CALLBACK_REGISTRY: MutableMapping[str, CallbackFn] = {
    "free_days": free_days_callback,
    "vpt_coexposure": vpt_coexposure_callback,
    "bmi": _callback_bmi,
    "anion_gap": _callback_anion_gap,
    "plateau_pressure": _callback_plateau_pressure,
    "cvp_artefact_filter": _callback_cvp_artefact_filter,
    "bounds_qc": _callback_bounds_qc,
    "persistent_critical_illness": _callback_persistent_critical_illness,
    "shock_index": _callback_shock_index,
    "modified_shock_index": _callback_modified_shock_index,
    "diastolic_shock_index": _callback_diastolic_shock_index,
    "bun_creatinine_ratio": _callback_bun_creatinine_ratio,
    "fena": lambda tables, ctx: _callback_fractional_excretion(tables, ctx, _FE.FENA),
    "feurea": lambda tables, ctx: _callback_fractional_excretion(tables, ctx, _FE.FEUREA),
    "nlr": _callback_nlr,
    "plr": _callback_plr,
    "corrected_calcium": _callback_corrected_calcium,
    "oxygenation_index": _callback_oxygenation_index,
    "egfr": _callback_egfr,
    "pulse_pressure": _callback_pulse_pressure,
    "avpu": _callback_avpu,
    "norepi_equiv": _callback_norepi_equiv,
    "gcs": _callback_gcs,
    "rrt_criteria": _callback_rrt_criteria,
    "urine_mlkgph": _callback_urine_mlkgph,
    "uo_6h": _callback_uo_6h,
    "uo_12h": _callback_uo_12h,
    "uo_24h": _callback_uo_24h,
    "sum_components": _callback_sum_components,
    "sofa_resp": _callback_sofa_resp,
    "sofa_coag": _callback_sofa_component(sofa_coag),
    "sofa_liver": _callback_sofa_component(sofa_liver),
    "sofa_cardio": _callback_sofa_component(sofa_cardio),
    "sofa_cns": _callback_sofa_component(sofa_cns),
    "sofa_renal": _callback_sofa_component(sofa_renal),
    "sofa_score": _callback_sofa_score,
    "mews_score": _callback_mews,
    "news_score": _callback_news,
    "qsofa_score": _callback_qsofa,
    "sirs_score": _callback_sirs,
    # PaFi = PaO2/FiO2 ratio (arterial oxygen pressure / inspired oxygen fraction)
    "pafi": lambda tables, ctx: _callback_pafi(tables, ctx, source_col_a="po2", source_col_b="fio2", output_col="pafi",
                                         database=getattr(ctx.data_source.config, 'name', '') if hasattr(ctx.data_source, 'config') and hasattr(ctx.data_source.config, 'name') else None),
    # SaFi = SpO2/FiO2 ratio.  Pulse oximetry only: o2sat also holds blood-gas
    # SaO2 (2026-11-03 audit round 2, G8).
    "safi": lambda tables, ctx: _callback_pafi(tables, ctx, source_col_a="spo2", source_col_b="fio2", output_col="safi",
                                         database=getattr(ctx.data_source.config, 'name', '') if hasattr(ctx.data_source, 'config') and hasattr(ctx.data_source.config, 'name') else None),
    "supp_o2": _callback_supp_o2,
    "supp_o2_aumc": _callback_supp_o2_aumc,
    "vent_ind": _callback_vent_ind,
    "urine24": _callback_urine24,
    "urine24_est": _callback_urine24_est,
    "urine_output_evidence": _callback_urine_output_evidence,
    "fluid_balance_admitted": _callback_fluid_balance_admitted,
    "fluid_balance_hourly": _callback_fluid_balance_hourly,
    "fluid_balance_cumulative": _callback_fluid_balance_cumulative,
    "vaso_ind": _callback_vaso_ind,
    "vaso_ind_rate": _callback_vaso_ind_rate,
    "sep3": _callback_sep3,
    "sep3_sofa2": _callback_sep3_sofa2,
    "vaso60": _callback_vaso60,
    "susp_inf": _callback_susp_inf,
    # SOFA-2 callbacks (2025 version with updated scoring logic)
    "sofa2_resp": _callback_sofa_component(sofa2_resp),
    "sofa2_coag": _callback_sofa_component(sofa2_coag),
    "sofa2_liver": _callback_sofa_component(sofa2_liver),
    "sofa2_cardio": _callback_sofa_component(sofa2_cardio),
    "sofa2_cns": _callback_sofa_component(sofa2_cns),
    "sofa2_cns_proxy_sensitivity": _callback_sofa_component(sofa2_cns_proxy_sensitivity),
    "sofa2_cns_delirium_tx_ascertainment": _callback_sofa_component(
        sofa2_cns_delirium_tx_ascertainment, value_dtype="string",
    ),
    "sofa2_cns_ascertainment": _callback_sofa_component(sofa2_cns_ascertainment, value_dtype="string"),
    "sofa2_renal": _callback_sofa_component(sofa2_renal),  # SOFA-2 version with RRT criteria
    "sofa2_score": _callback_sofa2_score,  # SOFA-2 总分计算（使用 sofa2_* 组件）
    "delirium_tx_alias": _callback_delirium_tx_alias,
    "delirium_tx_evidence": _callback_delirium_tx_evidence,
    # AUMC-specific callbacks
    "aumc_death": _callback_aumc_death,
    "sic_death": _callback_sic_death,
    "aumc_bxs": _callback_aumc_bxs,
    "aumc_rass": _callback_aumc_rass,
    "aumc_dur": _callback_aumc_dur,
    "blood_cell_ratio": _callback_blood_cell_ratio,
    "transform_fun(aumc_rass)": _callback_aumc_rass,  # Handle transform_fun wrapper
    "miiv_icu_patients_filter": _callback_miiv_icu_patients_filter,  # Filter MIMIC-IV patients to ICU only
    # MIMIC-III-specific callbacks
    "mimic_age": _callback_mimic_age,
    "transform_fun(mimic_age)": _callback_mimic_age,  # Handle transform_fun wrapper
    "mimic_abx_presc": _callback_mimic_abx_presc,
    "mimic_kg_rate": _callback_mimic_kg_rate,
    # Simple passthrough callbacks for concepts that just load from source
    "tco2": lambda tables, ctx: _callback_simple_passthrough(tables, ctx, "tco2"),
    "ca": lambda tables, ctx: _callback_simple_passthrough(tables, ctx, "ca"),
    # Ventilator parameters
    "driving_pressure": _callback_driving_pressure,
    "driving_pressure_controlled": _callback_driving_pressure_controlled,
    # KDIGO AKI callbacks (loaded from kdigo_aki module)
    "kdigo_aki": _callback_kdigo_aki,
    "kdigo_creatinine": _callback_kdigo_creatinine,
    "kdigo_uo": _callback_kdigo_uo,
    "kdigo_creatinine_input": lambda tables, ctx: _callback_kdigo_input_alias(
        tables, ctx, "crea"
    ),
    "kdigo_urine_input": lambda tables, ctx: _callback_kdigo_input_alias(
        tables, ctx, "urine"
    ),
    "acute_rrt_input": lambda tables, ctx: _callback_kdigo_input_alias(
        tables, ctx, "rrt"
    ),
}

def register_callback(name: str, func: CallbackFn) -> None:
    """Register a new concept callback."""

    CALLBACK_REGISTRY[name] = func

def _prepare_gcs_grid(tables, ctx, grid):
    if ctx.component_time_unit != "min":
        return tables, replace(ctx, interval=grid)

    from .window_expansion import publish_inclusive_any_window

    # LOCF compares numeric offsets directly. Keep those offsets in minutes.
    ctx = replace(ctx, kwargs={**ctx.kwargs, "valid_win": ctx.kwargs.get("valid_win", 6.0) * 60})
    airway = tables.get("ett_gcs")
    if airway is None:
        return tables, ctx
    published = publish_inclusive_any_window(airway, "ett_gcs", grid / pd.Timedelta(hours=1))
    if isinstance(published, ICUTable) and published.index_column:
        idx = published.index_column
        if pd.api.types.is_numeric_dtype(published.data[idx]):
            cells = published.data.assign(**{idx: published.data[idx] * 60})
            published = replace(published, data=cells, time_basis="icu_relative_minutes")
    return {**tables, "ett_gcs": published}, ctx


def _prepare_vent_ind_windows(tables, ctx):
    from ..table.duration import UNIT_HOURS, set_dur_var_unit

    mech = tables.get("mech_vent")
    database = getattr(getattr(ctx.data_source, "config", None), "name", "")
    if (
        not isinstance(mech, WinTbl)
        or mech.data.empty
        or str(database).lower() not in {"miiv", "miiv_demo"}
        or not pd.api.types.is_datetime64_any_dtype(mech.data[mech.index_var])
        or not hasattr(ctx.resolver, "_align_time_to_admission")
    ):
        return tables

    start, duration = mech.index_var, mech.dur_var
    rows = pd.RangeIndex(len(mech.data))
    windows = mech.data[[*mech.id_vars, start, duration]].rename(
        columns={duration: "dur_var"}
    )
    windows["_vent_window_row"] = rows
    set_dur_var_unit(windows, mech.dur_unit)
    aligned = ctx.resolver._align_time_to_admission(
        windows, ctx.data_source, list(mech.id_vars), start
    )
    # The clipper may drop rows. Keep the starts and durations paired with the original evidence.
    aligned = aligned.set_index("_vent_window_row").reindex(rows)
    result = mech.copy()
    result.data[start] = aligned[start].to_numpy()
    result.data[duration] = aligned["dur_var"].to_numpy()
    result.dur_unit = UNIT_HOURS
    set_dur_var_unit(result.data, UNIT_HOURS)
    return {**tables, "mech_vent": result}


def _prepare_eicu_vaso60_clock(tables, time_unit, origin):
    """Recover the source-minute clock before merging the duration windows."""
    prepared = tables.copy()
    numeric_clock = False
    is_numeric = pd.api.types.is_numeric_dtype
    for name, table in tables.items():
        frame, index, value = table.data, table.index_column, table.value_column or name
        columns = {}
        if index in frame and is_numeric(frame[index]):
            minutes = frame[index] * (60 if time_unit == "h" else 1)
            columns[index] = origin + pd.to_timedelta(minutes.round(), unit="min")
            numeric_clock = True
        if name.endswith("_dur") and value in frame and is_numeric(frame[value]):
            columns[value] = pd.to_timedelta((frame[value] * 60).round(), unit="min")
        if columns:
            prepared[name] = replace(table, data=frame.assign(**columns))
    return prepared, numeric_clock


def execute_concept_callback(
    name: str,
    tables: Dict[str, ICUTable],
    ctx: ConceptCallbackContext,
) -> ICUTable:
    """Execute a registered concept callback."""

    pins = (ctx.kwargs or {}).get("_definition_version_pins", ()) if ctx is not None else ()
    if ("sep3", "sep3@mimic_code_v3_0_1") in pins:
        if name == "susp_inf":
            return _callback_mimic_susp_inf(tables, ctx)
        if name == "sep3":
            return _callback_mimic_sep3(tables, ctx)

    func = CALLBACK_REGISTRY.get(name)
    if func is None:
        raise NotImplementedError(f"Concept-level callback '{name}' not implemented.")
    if ctx is not None and name in {"gcs", "sofa_resp", "supp_o2"}:
        hour = pd.Timedelta(hours=1)
        requested = pd.to_timedelta(ctx.component_interval or ctx.interval)
        minute_grid = minute_resolution_requested(ctx.kwargs, requested)
        subhour = requested is not None and requested < hour
        if name == "gcs" and (subhour or ctx.component_time_unit == "min"):
            tables, ctx = _prepare_gcs_grid(tables, ctx, requested if minute_grid else hour)
        elif name != "gcs" and minute_grid and isinstance(vent := tables.get("vent_ind"), WinTbl):
            ids, index = vent.id_vars, vent.index_var
            points = _expand_wintbl_to_hourly(
                vent.data, ids, index, vent.dur_var, index, interval_hours=requested / hour
            )
            tables = {**tables, "vent_ind": ICUTable(points, ids, index, "vent_ind")}
    if name == "vent_ind" and ctx is not None:
        tables = _prepare_vent_ind_windows(tables, ctx)
    config = getattr(getattr(ctx, "data_source", None), "config", None)
    if name == "vaso60" and getattr(config, "name", None) in {"eicu", "eicu_demo"}:
        origin = pd.Timestamp("2000-01-01")
        tables, numeric_clock = _prepare_eicu_vaso60_clock(
            tables, ctx.component_time_unit, origin
        )
        result = func(tables, ctx)
        index = result.index_column
        if numeric_clock and pd.api.types.is_datetime64_any_dtype(result.data[index]):
            unit = pd.Timedelta(1, unit=ctx.component_time_unit)
            result.data[index] = (result.data[index] - origin) / unit
        return result
    return func(tables, ctx)


# Note: _apply_convert_unit_post_agg was removed (dead code).
# Unit conversion is now handled inline in DuckDB via CASE WHEN + regexp_matches
# in datasource.py's load_bucketed_table_aggregated().
