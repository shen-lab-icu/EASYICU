"""
EasyICU 内存管理模块

解决 pandas/numpy 中间 DataFrame 导致的 glibc 内存碎片问题。
核心策略：
1. gc.collect() + malloc_trim(0) 回收碎片内存
2. 自动内存估算 + 智能分批
3. 子进程隔离（可选，用于16GB以下内存环境）

Usage:
    from easyicu.runtime.memory_manager import release_memory, auto_batch_size
    
    # 在关键点释放碎片内存
    release_memory()
    
    # 自动计算最佳 batch_size
    batch = auto_batch_size(['sofa'], 'miiv')
"""

import os
import gc
import sys
import time
import ctypes
import json
import logging
import math
import tempfile
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Optional, List, Literal, Union, Dict

import pandas as pd

logger = logging.getLogger(__name__)


class ExtractionCacheStats:
    """Module-local counters and a transferable cache of unmapped schemas."""

    _MAX_UNMAPPED = 256

    def __init__(self, unmapped=()):
        self.unmapped = {tuple(key): tuple(ids) for key, ids in unmapped}
        self.tables = {}
        self.batches = 0
        self._lock = Lock()

    def empty_schema(self, key, id_columns):
        with self._lock:
            if key in self.unmapped:
                return self.unmapped[key], True
            ids = tuple(id_columns())
            if len(self.unmapped) < self._MAX_UNMAPPED:
                self.unmapped[key] = ids
            return ids, False

    def lookup(self, table, hit):
        with self._lock:
            counts = self.tables.setdefault(table, {"hits": 0, "misses": 0})
            counts["hits" if hit else "misses"] += 1

    def unmapped_schemas(self):
        return list(self.unmapped.items())

    def absorb_batch(self, receipt):
        for table, counts in receipt["tables"].items():
            totals = self.tables.setdefault(table, {"hits": 0, "misses": 0})
            totals["hits"] += counts["hits"]
            totals["misses"] += counts["misses"]
        for key, ids in receipt["unmapped"]:
            self.empty_schema(tuple(key), lambda: ids)


extraction_cache_stats = ContextVar("extraction_cache_stats", default=None)


@contextmanager
def observe_extraction_cache(unmapped=()):
    stats = ExtractionCacheStats(unmapped)
    token = extraction_cache_stats.set(stats)
    try:
        yield stats
    finally:
        extraction_cache_stats.reset(token)


@dataclass(frozen=True)
class EffectiveMemoryInfo:
    """Host memory after applying the current cgroup-v2 memory envelope.

    Linux containers commonly expose the host's full RAM through ``psutil``.
    The usable memory for this process is instead bounded by ``memory.max``
    and the remaining allowance is ``memory.max - memory.current``.  Keeping
    both host and effective values makes runtime selection auditable while the
    same helper remains portable on macOS and Windows.
    """

    host_total_mb: float
    host_available_mb: float
    effective_total_mb: float
    effective_available_mb: float
    source: str
    cgroup_limit_mb: Optional[float] = None
    cgroup_current_mb: Optional[float] = None

    def to_manifest_dict(self) -> Dict[str, Union[str, float, None]]:
        """Return stable, rounded values suitable for a run manifest."""

        return {
            "source": self.source,
            "host_total_mb": round(self.host_total_mb, 1),
            "host_available_mb": round(self.host_available_mb, 1),
            "effective_total_mb": round(self.effective_total_mb, 1),
            "effective_available_mb": round(self.effective_available_mb, 1),
            "cgroup_limit_mb": (
                None
                if self.cgroup_limit_mb is None
                else round(self.cgroup_limit_mb, 1)
            ),
            "cgroup_current_mb": (
                None
                if self.cgroup_current_mb is None
                else round(self.cgroup_current_mb, 1)
            ),
        }


def _host_memory_mb() -> tuple[float, float]:
    """Return physical host total/available memory with portable fallbacks."""

    try:
        import psutil

        memory = psutil.virtual_memory()
        return memory.total / (1024**2), memory.available / (1024**2)
    except Exception:
        pass

    try:
        values: Dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                key, separator, raw = line.partition(":")
                if separator and raw.split():
                    values[key] = int(raw.split()[0])
        total_kb = values["MemTotal"]
        available_kb = values.get("MemAvailable", values.get("MemFree", 0))
        return total_kb / 1024.0, available_kb / 1024.0
    except (OSError, KeyError, ValueError):
        # Conservative, deterministic fallback for minimal Python installs.
        return 16 * 1024.0, 8 * 1024.0


def _current_cgroup_v2_dir(cgroup_root: Path) -> Optional[Path]:
    """Resolve the current unified cgroup directory, if one is mounted."""

    # On a non-namespaced host, /sys/fs/cgroup is the mount root and the
    # process-relative path is reported by the unified ``0::`` entry.
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as handle:
            for line in handle:
                hierarchy, controllers, relative = line.rstrip().split(":", 2)
                if hierarchy == "0" and not controllers:
                    candidate = cgroup_root / relative.lstrip("/")
                    if (candidate / "memory.max").is_file():
                        return candidate
    except (OSError, ValueError):
        pass
    # In a cgroup namespace, the mounted root already represents the current
    # process (and /proc/self/cgroup normally reports ``0::/``).  This is also
    # the injectable layout used by unit tests.
    if (cgroup_root / "memory.max").is_file():
        return cgroup_root
    return None


def _read_cgroup_v2_memory_mb(
    cgroup_root: Union[str, Path],
) -> tuple[Optional[float], Optional[float]]:
    """Read finite ``memory.max`` and ``memory.current`` values in MiB."""

    directory = _current_cgroup_v2_dir(Path(cgroup_root))
    if directory is None:
        return None, None
    try:
        raw_limit = (directory / "memory.max").read_text(encoding="utf-8").strip()
        if raw_limit == "max":
            return None, None
        limit_bytes = int(raw_limit)
        if limit_bytes <= 0:
            return None, None
    except (OSError, ValueError):
        return None, None
    try:
        current_bytes = int(
            (directory / "memory.current").read_text(encoding="utf-8").strip()
        )
    except (OSError, ValueError):
        current_bytes = 0
    return limit_bytes / (1024**2), max(0, current_bytes) / (1024**2)


def get_effective_memory_info(
    *,
    cgroup_root: Optional[Union[str, Path]] = None,
    host_total_mb: Optional[float] = None,
    host_available_mb: Optional[float] = None,
) -> EffectiveMemoryInfo:
    """Detect memory available to this process, including cgroup-v2 limits.

    ``host_*`` and ``cgroup_root`` are injectable so the policy can be tested
    without changing the machine running the tests.  On macOS and Windows the
    psutil-backed host values are returned unchanged.
    """

    detected_total, detected_available = _host_memory_mb()
    host_total = max(
        0.0,
        float(detected_total if host_total_mb is None else host_total_mb),
    )
    host_available = max(
        0.0,
        float(
            detected_available
            if host_available_mb is None
            else host_available_mb
        ),
    )
    host_available = min(host_available, host_total)

    limit_mb: Optional[float] = None
    current_mb: Optional[float] = None
    if sys.platform.startswith("linux"):
        limit_mb, current_mb = _read_cgroup_v2_memory_mb(
            cgroup_root or "/sys/fs/cgroup"
        )

    if limit_mb is None:
        return EffectiveMemoryInfo(
            host_total_mb=host_total,
            host_available_mb=host_available,
            effective_total_mb=host_total,
            effective_available_mb=host_available,
            source="host",
        )

    effective_total = min(host_total, max(0.0, limit_mb))
    cgroup_available = max(0.0, limit_mb - float(current_mb or 0.0))
    effective_available = min(
        host_available,
        effective_total,
        cgroup_available,
    )
    return EffectiveMemoryInfo(
        host_total_mb=host_total,
        host_available_mb=host_available,
        effective_total_mb=effective_total,
        effective_available_mb=effective_available,
        source="cgroup_v2",
        cgroup_limit_mb=limit_mb,
        cgroup_current_mb=current_mb,
    )


def positive_memory_budget_mb(value) -> float:
    """Parse a finite, positive memory budget in MiB."""
    if isinstance(value, bool):
        raise ValueError("memory budget must be a positive number of MiB")
    budget = float(value)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("memory budget must be a positive number of MiB")
    return budget


@dataclass(frozen=True)
class ExtractionMemoryBudget:
    budget_mb: float
    source: Literal["detected_default", "user_setting", "cli_flag", "explicit_argument"]
    effective_memory: EffectiveMemoryInfo

    @property
    def planning_available_mb(self) -> float:
        """Use current headroom for automatic planning within the safe budget."""
        if self.source == "detected_default":
            return min(self.budget_mb, self.effective_memory.effective_available_mb)
        return self.budget_mb

    def to_manifest_dict(self) -> Dict:
        return {
            "budget_mb": self.budget_mb,
            "source": self.source,
            "effective_memory": self.effective_memory.to_manifest_dict(),
        }


def resolve_extraction_memory_budget(
    budget_mb: float | None = None, *,
    source: Literal["user_setting", "cli_flag", "explicit_argument"] = "explicit_argument",
) -> ExtractionMemoryBudget:
    """Resolve the extraction budget from the effective total memory envelope."""
    memory = get_effective_memory_info()
    if budget_mb is None:
        return ExtractionMemoryBudget(
            positive_memory_budget_mb(memory.effective_total_mb * 0.75),
            "detected_default",
            memory,
        )
    return ExtractionMemoryBudget(positive_memory_budget_mb(budget_mb), source, memory)


# ============================================================
# 内存释放
# ============================================================

_libc = None
_pa_pool = None  # 懒加载 pyarrow default_memory_pool
_last_gc_time: float = 0.0
_GC_MIN_INTERVAL: float = 30.0  # 最小gc间隔（秒），避免高频gc浪费CPU

def _get_libc():
    """懒加载 libc"""
    global _libc
    if _libc is None:
        try:
            _libc = ctypes.CDLL('libc.so.6')
        except OSError:
            _libc = False  # 标记为不可用
    return _libc if _libc is not False else None


def _get_pyarrow_pool():
    """懒加载 pyarrow default_memory_pool。若 pyarrow 不可用或 pool 无
    release_unused，则缓存 False，后续直接跳过。"""
    global _pa_pool
    if _pa_pool is None:
        try:
            import pyarrow as pa
            pool = pa.default_memory_pool()
            if hasattr(pool, 'release_unused'):
                _pa_pool = pool
            else:
                _pa_pool = False  # 老版本 pyarrow 不支持
        except Exception:
            _pa_pool = False
    return _pa_pool if _pa_pool is not False else None


def release_memory(aggressive: bool = False) -> int:
    """
    释放碎片内存，返回回收的 MB 数。
    
    调用 gc.collect() + malloc_trim(0) 将碎片化的堆内存归还操作系统。
    另外调用 pyarrow.default_memory_pool().release_unused() 释放 Arrow
    缓冲区未使用部分（DuckDB→Arrow→pandas 路径会留下大量 Arrow buffer，
    EasyICU profile 显示 pool.max_memory 单次可达 1.2 GB）。
    对于 pandas/numpy 密集操作后效果显著（可回收 10-30%）。
    
    🚀 性能优化：添加时间节流，避免高频gc.collect()浪费CPU。
    cProfile 显示41次gc.collect调用消耗1.3秒。现在限制最少30秒间隔。
    
    Args:
        aggressive: 如果 True，忽略节流限制，进行多轮 gc + trim
    
    Returns:
        估计回收的 MB 数（基于 RSS 变化）
    """
    global _last_gc_time
    
    # 🚀 非aggressive模式下，限制gc频率
    if not aggressive:
        now = time.monotonic()
        if now - _last_gc_time < _GC_MIN_INTERVAL:
            return 0  # 跳过——距上次gc太近
        _last_gc_time = now
    
    rss_before = get_rss_mb()
    
    if aggressive:
        # 多轮 gc 可以清除循环引用链
        for _ in range(3):
            gc.collect()
    else:
        gc.collect()
    
    # 释放 pyarrow 默认 pool 中未被引用的 Arrow buffer（DuckDB 路径累积）
    pa_pool = _get_pyarrow_pool()
    if pa_pool is not None:
        try:
            pa_pool.release_unused()
        except Exception:
            pass
    
    libc = _get_libc()
    if libc is not None and hasattr(libc, 'malloc_trim'):
        libc.malloc_trim(0)
    
    rss_after = get_rss_mb()
    freed = max(0, rss_before - rss_after)
    
    if freed > 50:
        logger.debug(f"💾 release_memory: reclaimed {freed:.0f} MB (RSS: {rss_before:.0f} → {rss_after:.0f})")
    
    return int(freed)


def get_rss_mb() -> float:
    """获取当前进程 RSS（常驻内存，MB）"""
    try:
        with open(f'/proc/{os.getpid()}/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    
    # fallback: resource module
    try:
        import resource
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports ru_maxrss in KiB; macOS/BSD reports bytes.
        if os.name == 'posix' and hasattr(os, 'uname') and os.uname().sysname == 'Darwin':
            return rss / (1024.0 ** 2)
        return rss / 1024.0
    except Exception:
        return 0.0


def get_available_memory_mb() -> float:
    """获取当前进程实际可用内存 (MB)，包含 Linux cgroup-v2 上限。"""

    return get_effective_memory_info().effective_available_mb


# ============================================================
# 内存估算
# ============================================================

# 每概念内存模型: (fixed_mb, marginal_mb_per_patient)
# 内存消耗 ≈ fixed + marginal × num_patients
#
# 🔧 2026-05-11 重新校准（基于 MIMIC-IV 实测，data on /Volumes/新加卷）：
#   分桶+DuckDB pushdown 让重概念的 peak 主要由"内部 hash join 工作集"决定，
#   而不是患者数。轻概念的 peak 由 output DataFrame 行数决定 (~0.16 KB/row)。
#
#   实测样本：
#     hr 单概念：    N=10k →  669 MB,  N=30k → 1034 MB  → (300, 0.020)
#     vitals 7个：   N=10k →  830 MB,  N=30k → 1552 MB  → 每概念约 (50, 0.0036)
#     chemistry 21个: N=10k →  599 MB                   → 每概念约 (15, 0.0019)
#     sofa1_full 7个（旧 MIIV 路径）: N=3k → 1602 MB, N=10k → 1670 MB
#     sep3 单概念：   N=3k → 2025 MB                    → 大固定开销
#
#   这些系数只为通用交互式加载提供保守启发；正式 release 的模块策略由
#   api.extraction 中未失效且通过硬内存上限验证的 profile 决定。
_MEMORY_COEFFICIENTS = {
    # (fixed_mb, marginal_mb_per_patient)
    # 重概念：DuckDB hash join 与递归依赖带来较大固定成本；数据库映射或
    # 概念语义改变后，边际成本必须重新实测，不能假设与 N 无关。
    'sofa':        (1700, 0.005),     # 实测 N=3k→1602, N=10k→1670（基本平）
    'sofa2':       (1800, 0.006),     # 比 sofa 略重
    'sep3':        (2000, 0.005),     # 实测 N=3k→2025
    'sep3_sofa1':  (2000, 0.005),
    'sep3_sofa2':  (2100, 0.006),
    'kdigo_aki':   (1500, 0.008),     # 时间窗口计算
    'aki_stage':   (1500, 0.008),
    # SOFA 子分数（共享 DuckDB 开销较低）
    'sofa_resp':   (400, 0.003),
    'sofa_coag':   (200, 0.002),
    'sofa_liver':  (150, 0.002),
    'sofa_cardio': (400, 0.004),
    'sofa_cns':    (250, 0.003),
    'sofa_renal':  (500, 0.005),
    'sofa2_resp':  (400, 0.003),
    'sofa2_coag':  (200, 0.002),
    'sofa2_liver': (150, 0.002),
    'sofa2_cardio':(400, 0.004),
    'sofa2_cns':   (250, 0.003),
    'sofa2_renal': (500, 0.005),
    # 高密度 vitals（chartevents，~500 rows/patient）
    'hr':    (300, 0.020),     # 实测 N=10k→669, N=30k→1034
    'sbp':   (250, 0.018),
    'dbp':   (250, 0.018),
    'map':   (250, 0.020),
    'resp':  (200, 0.015),
    'temp':  (200, 0.010),
    'spo2':  (250, 0.018),
    'etco2': (250, 0.015),
    # Lab 概念（labevents，~50-150 rows/patient，稀疏）
    'bili':  (100, 0.003),
    'crea':  (150, 0.005),
    'plt':   (150, 0.005),
    'glu':   (150, 0.005),
    'lact':  (200, 0.006),
    'k':     (100, 0.004),
    'na':    (100, 0.004),
    # 尿量
    'urine':   (400, 0.008),
    'urine24': (400, 0.010),
    # 其他
    'pafi':      (250, 0.005),
    'safi':      (250, 0.005),
    'gcs':       (250, 0.006),
    'mech_vent': (300, 0.005),
    'vent_ind':  (250, 0.004),
}

# 默认系数（未列出的概念）
_DEFAULT_COEFFICIENT = (200, 0.006)

# 数据库系数（基于每患者平均行数）
_DB_COEFFICIENTS = {
    'miiv': 1.0,      # 基准
    'eicu': 0.8,
    'aumc': 1.3,
    'hirid': 1.5,
    'mimic': 1.0,
    'sic': 2.0,
}

# 安全系数：覆盖峰值比最终 RSS 更高的情况
_SAFETY_MARGIN = 1.5

# 基础开销（Python + easyicu 初始化 + DuckDB 引擎），单位 MB
_BASE_MB = 300

# 工作集重叠系数（2026-06-11 重新校准）。
#
# 关键事实：`_MEMORY_COEFFICIENTS` 里的 (fixed, marginal) 是**单概念独立加载**
# 的峰值，而不是成组加载的增量。成组加载时各概念共享同一批源表扫描 / DuckDB
# hash 工作集，峰值由**最重的那个概念主导**，其余概念基本是叠加在已驻留工作集
# 上的少量增量——尤其是 score 组（如 sofa2 + 6 个子分数）：父概念 sofa2 递归
# 加载时已经把 6 个子分数全拉进来了，再把子分数列进概念列表只是重复计数。
#
# 因此组合成本不是 sum，而是 max + share*(sum-max)：
#   share=0 → 纯 max（完全重叠，适合"父+自身子分数"这类全冗余组）
#   share=1 → 纯 sum（完全独立，旧行为）
# 0.25 是旧 MIIV 实测点上的折中，只用于通用估算。它不是 eICU SOFA-2 的
# release 准入证据；2026-09-04 IMV 语义更新后的实测已经证明该路径可能随输出
# 网格和依赖物化显著增长。多个**独立**重概念仍随概念数增长以保留 OOM 保护。
_WORKINGSET_OVERLAP_SHARE = 0.25


def _combine_overlap(values: List[float]) -> float:
    """把一组单概念成本组合成成组加载的等效成本。

    max(values) + share * (sum(values) - max(values))。
    见 `_WORKINGSET_OVERLAP_SHARE` 的说明：成组加载共享源表工作集，
    峰值由最重概念主导，其余按 share 折扣叠加。
    """
    if not values:
        return 0.0
    mx = max(values)
    rest = sum(values) - mx
    return mx + _WORKINGSET_OVERLAP_SHARE * rest


def _combined_coefficients(concepts: List[str]) -> tuple:
    """返回成组加载的 (combined_fixed_mb, combined_marginal_mb_per_patient)。

    `estimate_memory_mb` 与 `auto_batch_size` 共用此函数，保证两者的内存
    模型完全一致（反算 batch_size 时必须用同一组合规则）。
    """
    fixed_list = []
    marginal_list = []
    for c in concepts:
        fixed, marginal = _MEMORY_COEFFICIENTS.get(c, _DEFAULT_COEFFICIENT)
        fixed_list.append(fixed)
        marginal_list.append(marginal)
    return _combine_overlap(fixed_list), _combine_overlap(marginal_list)


def estimate_memory_mb(
    concepts: List[str],
    database: str,
    num_patients: int,
) -> float:
    """
    估算加载给定概念所需的峰值内存 (MB)。

    模型：memory = (base + combined_fixed + combined_marginal * db_coeff * N) * safety

    其中 combined_fixed / combined_marginal 由 `_combined_coefficients` 用
    "max + share*rest" 的重叠模型从单概念系数组合而来（见
    `_WORKINGSET_OVERLAP_SHARE`）。这反映实测的"成组加载共享工作集、峰值由
    最重概念主导"行为，而不是把各单概念峰值简单相加。

    该模型来自旧 MIIV 交互式路径，只能作为没有模块级 profile 时的启发式估算。
    正式 release 不以这里的估计准入 one-shot；它使用
    ``easyicu.api.extraction`` 中逐数据库、逐模块的进程树 RSS 实测证据。概念映射、
    输出网格或依赖语义改变时，对应 profile 必须先失效并重新测量。

    Args:
        concepts: 概念列表
        database: 数据库名称
        num_patients: 患者数量

    Returns:
        估计峰值内存 (MB)
    """
    combined_fixed, combined_marginal = _combined_coefficients(concepts)

    # 数据库系数（影响边际成本：不同DB每患者行数不同）
    db_coeff = _DB_COEFFICIENTS.get(database, 1.0)

    estimated = (
        _BASE_MB
        + combined_fixed
        + combined_marginal * db_coeff * num_patients
    ) * _SAFETY_MARGIN

    return estimated


# ============================================================
# 提取分批的统一默认：最多切几份
# ============================================================
# ICU 队列即使 ~20 万患者（eICU 最大库）也至多切 3 份即可完成提取——配合每模块
# 流式落盘（extract_database 每个概念算完立刻 to_parquet、不在内存累积）+ DuckDB
# memory_limit 封顶后溢出落盘，单份峰值受控。切更多份只会让 chartevents /
# labevents 等共享大表被重复扫描，正是"提取怎么这么慢"的根因。
#
# 这是 EasyICU 全库统一默认，所有调用方共用，**不应**由使用者每次手调
# batch_size / 内存预算等一堆易漂移的参数。要覆盖极端机器仍可显式传 batch_size
# 或设 EASYICU_ONESHOT_BUDGET_MB，但默认的份数上限固定为此值。
MAX_EXTRACT_CHUNKS = 3


def _ceil_div(a: int, b: int) -> int:
    """正整数向上取整除法（不引入 float / math 依赖）。"""
    b = int(b)
    if b <= 0:
        return int(a)
    return -(-int(a) // b)


def auto_batch_size(
    concepts: List[str],
    database: str,
    total_patients: int,
    available_memory_mb: Optional[float] = None,
    memory_limit_ratio: float = 0.6,
) -> Optional[int]:
    """
    自动计算最佳 batch_size。
    
    如果整个 cohort 可以放入可用内存的 60%，返回 None（不需要分批）。
    否则返回一个合适的 batch_size。
    
    Args:
        concepts: 概念列表
        database: 数据库名称
        total_patients: 总患者数
        available_memory_mb: 可用内存 (MB)，None=自动检测
        memory_limit_ratio: 使用可用内存的比例上限
    
    Returns:
        None 表示不需要分批，int 表示推荐的 batch_size
    """
    if available_memory_mb is None:
        available_memory_mb = get_available_memory_mb()
    
    memory_budget = available_memory_mb * memory_limit_ratio
    
    # 估算全量加载的内存需求
    full_estimate = estimate_memory_mb(concepts, database, total_patients)
    
    if full_estimate <= memory_budget:
        logger.debug(
            f"📊 Memory estimate: {full_estimate:.0f}MB < budget {memory_budget:.0f}MB, "
            f"no batching needed ({total_patients} patients)"
        )
        return None
    
    # 需要分批：份数 = 把估算峰值压到预算内所需的**最小**份数，但硬顶
    # MAX_EXTRACT_CHUNKS 份（默认 3）。这直接实现"~20 万患者最多切 3 份"的统一
    # 默认——不再反算出可能几十份的 batch_size，也不再有 batch_size=500 那种
    # 无意义小批。每份患者数 = ceil(total / 份数)，配合每模块流式落盘 + DuckDB
    # 溢出落盘，单份峰值受控；再多份只是重复扫共享大表、纯浪费时间。
    n_chunks = _ceil_div(int(full_estimate), max(1, int(memory_budget)))
    n_chunks = min(n_chunks, MAX_EXTRACT_CHUNKS)

    if n_chunks <= 1:
        logger.debug(
            f"📊 Memory estimate: 1 part is enough (estimated {full_estimate:.0f}MB / budget "
            f"{memory_budget:.0f}MB, limit {MAX_EXTRACT_CHUNKS} parts), no batching"
        )
        return None

    # 每份患者数向上取整到 1000 便于阅读；向上取整只会让实际份数 ≤ n_chunks，
    # 不会因取整反而多出一份。
    batch_size = _ceil_div(total_patients, n_chunks)
    batch_size = _ceil_div(batch_size, 1000) * 1000

    # 极端情况：若一份已覆盖全队列，则不分批
    if batch_size >= total_patients:
        logger.debug(
            f"📊 Memory estimate: batch_size ({batch_size}) >= total ({total_patients}), no batching"
        )
        return None

    logger.info(
        f"📊 Automatic batching: {total_patients} patients → {_ceil_div(total_patients, batch_size)} parts"
        f"(limit {MAX_EXTRACT_CHUNKS}), estimated peak {full_estimate:.0f}MB > budget "
        f"{memory_budget:.0f}MB, batch_size={batch_size}"
    )

    return batch_size


# ============================================================
# 子进程隔离批处理
# ============================================================

def _fork_and_run(target, args) -> int:
    """
    使用 os.fork() 在子进程中运行 target(args)。

    绕过 multiprocessing.Process 的 daemon 限制——daemon 进程不允许
    创建 mp.Process 子进程，但 os.fork() 不受此限制。
    子进程退出后 OS 完整回收所有内存（包括 pymalloc arena 碎片）。

    Args:
        target: 可调用对象，签名 target(args)
        args: 传给 target 的参数

    Returns:
        子进程退出码（0 表示成功）
    """
    timeout_s = float(os.environ.get('EASYICU_BATCH_TIMEOUT_SEC', '3600'))
    pid = os.fork()
    if pid == 0:
        # ---- 子进程 ----
        try:
            target(args)
            os._exit(0)
        except SystemExit as e:
            os._exit(e.code if isinstance(e.code, int) else 1)
        except Exception:
            import traceback
            traceback.print_exc()
            os._exit(1)
    else:
        # ---- 父进程 ----
        # 2026-05-20 fix (Bug E6): the previous version called
        #   os.waitpid(pid, 0)
        # which blocks forever. If a child process hangs (deadlock in
        # DuckDB, stuck mutex, OOM-but-not-killed-yet, …) the parent
        # waits forever — observed on real benchmarks. Poll with
        # WNOHANG, and force-kill after a generous timeout so the
        # convoy can move on. Same envelope as _popen_and_run (1 h).
        import signal
        start = time.monotonic()
        while True:
            try:
                done_pid, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                return -1
            if done_pid != 0:
                break
            if time.monotonic() - start > timeout_s:
                logger.warning(
                    f"⚠️ child pid={pid} exceeded {timeout_s:.0f}s, terminating"
                )
                try:
                    os.kill(pid, signal.SIGTERM)
                    # give it a moment to flush
                    for _ in range(50):
                        done_pid, status = os.waitpid(pid, os.WNOHANG)
                        if done_pid != 0:
                            break
                        time.sleep(0.1)
                    else:
                        os.kill(pid, signal.SIGKILL)
                        os.waitpid(pid, 0)
                except OSError:
                    pass
                raise TimeoutError(f"worker timed out after {timeout_s:g}s")
            time.sleep(0.2)
        if hasattr(os, 'waitstatus_to_exitcode'):
            return os.waitstatus_to_exitcode(status)
        # Python < 3.9 fallback
        if os.WIFEXITED(status):
            return os.WEXITSTATUS(status)
        return -1


def _popen_and_run(args: dict, temp_dir: str, batch_num: int) -> int:
    """
    使用 subprocess.Popen 在完全独立的进程中运行 _subprocess_load_worker。

    解决 Windows daemon 进程无法创建 multiprocessing.Process 子进程的问题：
    - multiprocessing.Process.start() 在 daemon 中抛出 AssertionError
    - os.fork() 在 Windows 上不存在
    - subprocess.Popen (CreateProcess) 不受 daemon 限制

    子进程退出后 OS 完整回收所有内存（包括 pymalloc arena 碎片），
    提供与 Linux os.fork() 等价的内存隔离效果。

    Args:
        args: 传给 _subprocess_load_worker 的参数字典
        temp_dir: 临时目录路径
        batch_num: 批次编号

    Returns:
        子进程退出码（0 表示成功）
    """
    import subprocess
    import sys
    import json

    # 序列化 args 到 JSON 文件（patient_ids 可能含 numpy int64，需转换）
    args_file = os.path.join(temp_dir, f'_args_{batch_num:04d}.json')
    _json_safe = dict(args)
    if 'patient_ids' in _json_safe and _json_safe['patient_ids']:
        _json_safe['patient_ids'] = {
            k: [int(x) for x in v]
            for k, v in _json_safe['patient_ids'].items()
        }
    # 确保子进程能 import easyicu（处理非 pip 安装的开发模式）
    env = os.environ.copy()
    _easyicu_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _existing_pp = env.get('PYTHONPATH', '')
    if _easyicu_parent not in _existing_pp:
        env['PYTHONPATH'] = _easyicu_parent + os.pathsep + _existing_pp

    _code = (
        "import sys, json; "
        "from easyicu.runtime.memory_manager import _subprocess_load_worker; "
        "f = open(sys.argv[1], encoding='utf-8'); args = json.load(f); f.close(); "
        "_subprocess_load_worker(args)"
    )

    timeout_s = float(os.environ.get('EASYICU_BATCH_TIMEOUT_SEC', '3600'))
    try:
        with open(args_file, 'w', encoding="utf-8") as f:
            json.dump(_json_safe, f)
        result = subprocess.run(
            [sys.executable, '-c', _code, args_file],
            env=env,
            timeout=timeout_s,
        )
        return result.returncode
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"worker timed out after {timeout_s:g}s") from exc
    finally:
        try:
            os.unlink(args_file)
        except Exception:
            pass


def _subprocess_load_worker(args: dict) -> None:
    """
    在子进程中加载概念数据的 worker 函数。
    
    子进程退出后，其所有内存（包括碎片）完全归还 OS。
    
    Args:
        args: 包含 concepts, patient_ids, database, data_path, interval,
              output_prefix, easyicu_data_path 等参数
    """
    import os
    # 设置环境变量
    if args.get('easyicu_data_path'):
        os.environ['EASYICU_DATA_PATH'] = args['easyicu_data_path']
    
    # 在子进程中导入（避免 fork 问题）
    from easyicu.api import load_concepts as _load_concepts
    
    load_kwargs = dict(args.get('load_kwargs') or {})
    absence_sink = None
    if args.get("collect_typed_absences"):
        from ..concept.availability_signal import TypedAbsenceSink

        absence_sink = TypedAbsenceSink()
        load_kwargs["_typed_absence_sink"] = absence_sink

    cache_scope = (
        observe_extraction_cache(args["unmapped_schemas"])
        if "unmapped_schemas" in args else nullcontext()
    )
    with cache_scope as cache_stats:
        result = _load_concepts(
            concepts=args['concepts'],
            patient_ids=args['patient_ids'],
            database=args['database'],
            data_path=args.get('data_path'),
            verbose=False,
            r_compatible=args.get('r_compatible', True),
            merge=args.get('merge', True),
            dict_path=args.get('dict_path'),
            use_sofa2=args.get('use_sofa2', False),
            **load_kwargs,
        )
    
    output_prefix = args['output_prefix']
    if not isinstance(result, (pd.DataFrame, dict)):
        raise TypeError(f"unexpected batch result type: {type(result).__name__}")
    shards = _write_batch_result_to_parquet(result, output_prefix)
    # Write the receipt last. An empty shard list proves a completed empty load.
    receipt = {"shards": sorted(Path(path).name for path in shards)}
    if absence_sink is not None:
        receipt["absences"] = absence_sink.codes()
    if cache_stats is not None:
        receipt["cache"] = {
            "tables": cache_stats.tables, "unmapped": cache_stats.unmapped_schemas(),
        }
    Path(f"{output_prefix}.receipt.json").write_text(json.dumps(receipt), encoding="utf-8")


def _estimate_result_size_mb(result: Union[pd.DataFrame, Dict[str, pd.DataFrame]]) -> float:
    """Estimate in-memory size of a batch result in MB."""
    if isinstance(result, pd.DataFrame):
        if result.empty:
            return 0.0
        return float(result.memory_usage(deep=True).sum()) / 1024.0 / 1024.0

    if isinstance(result, dict):
        total = 0.0
        for value in result.values():
            df = value
            if hasattr(value, 'data') and isinstance(value.data, pd.DataFrame):
                df = value.data
            if isinstance(df, pd.DataFrame) and not df.empty:
                total += float(df.memory_usage(deep=True).sum()) / 1024.0 / 1024.0
        return total

    return 0.0


def _write_batch_result_to_parquet(
    result: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    output_prefix: str,
) -> List[str]:
    """Persist a batch result and return the paths of its parquet shards."""
    paths = []
    if isinstance(result, pd.DataFrame):
        if not result.empty:
            path = f"{output_prefix}.parquet"
            result.to_parquet(path, index=False, engine='pyarrow')
            paths.append(path)
        return paths

    if isinstance(result, dict):
        for name, frame in result.items():
            df = frame
            if hasattr(frame, 'data') and isinstance(frame.data, pd.DataFrame):
                df = frame.data
            if isinstance(df, pd.DataFrame) and not df.empty:
                path = f"{output_prefix}.{name}.parquet"
                df.to_parquet(path, index=False, engine='pyarrow')
                paths.append(path)
    return paths


def _should_spill_inprocess_batches(
    *,
    memory_efficient: bool,
    num_batches: int,
    estimated_total_mb: float,
    buffered_mb: float,
) -> bool:
    """Decide whether in-process batching should spill intermediate results to disk."""
    if num_batches <= 1:
        return False

    if memory_efficient:
        return True

    if estimated_total_mb <= 0 and buffered_mb <= 0:
        return False

    available_mb = get_available_memory_mb()
    spill_threshold_mb = min(max(available_mb * 0.25, 1024.0), 4096.0)
    return estimated_total_mb >= spill_threshold_mb or buffered_mb >= spill_threshold_mb


def _merge_buffered_batches(
    buffered_batches: List[Union[pd.DataFrame, Dict[str, pd.DataFrame]]]
) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Merge in-memory buffered batch results without writing temporary parquet files."""
    if not buffered_batches:
        return pd.DataFrame()

    first = next((item for item in buffered_batches if item is not None), None)
    if first is None:
        return pd.DataFrame()

    if isinstance(first, dict):
        grouped: Dict[str, List[pd.DataFrame]] = {}
        for batch in buffered_batches:
            if not isinstance(batch, dict):
                continue
            for name, frame in batch.items():
                # 处理 ICUTable/TsTbl/WinTbl 等具有 .data 属性的表对象
                df = frame
                if hasattr(frame, 'data') and isinstance(frame.data, pd.DataFrame):
                    df = frame.data
                if isinstance(df, pd.DataFrame) and not df.empty:
                    grouped.setdefault(name, []).append(df)
        return {
            name: pd.concat(frames, ignore_index=True, sort=False, copy=False)
            for name, frames in grouped.items()
            if frames
        }

    frames = [frame for frame in buffered_batches if isinstance(frame, pd.DataFrame) and not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False, copy=False)


def _read_spilled_batch(path: Path) -> pd.DataFrame:
    import pyarrow as pa

    try:
        return pd.read_parquet(path, engine='pyarrow')
    except (OSError, pa.ArrowException) as exc:
        raise RuntimeError(
            f"batch_spill_unreadable: {path.name} ({type(exc).__name__}: {exc})"
        ) from exc


def _merge_parquet_batches(temp_dir: str) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Merge parquet shards produced by batch loading."""
    from collections import defaultdict
    import re

    temp_path = Path(temp_dir)
    flat_files = sorted(
        f for f in temp_path.glob('batch_*.parquet')
        if re.fullmatch(r'batch_\d{4,}\.parquet', f.name)
    )
    dict_files = sorted(temp_path.glob('batch_*.*.parquet'))

    # A spilled batch is this run's own output: one that cannot be read back
    # fails the load (batch_spill_unreadable) instead of dropping its rows.
    if flat_files:
        frames = [_read_spilled_batch(f) for f in flat_files]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True, sort=False, copy=False)

    grouped: Dict[str, List[Path]] = defaultdict(list)
    for f in dict_files:
        try:
            parts = f.name.split('.')
            if len(parts) < 3:
                continue
            concept = '.'.join(parts[1:-1])
            grouped[concept].append(f)
        except Exception as e:
            logger.warning(f"⚠️ Reading {f} failed: {e}")

    merged: Dict[str, pd.DataFrame] = {}
    for concept, files in grouped.items():
        frames = [_read_spilled_batch(f) for f in files]
        if frames:
            merged[concept] = pd.concat(frames, ignore_index=True, sort=False, copy=False)
            del frames
            release_memory()

    return merged


def _run_batch_process(args: dict, attempt_dir: Path, batch_num: int, mode: str) -> Optional[int]:
    """Run one nested batch, returning its exit status after it stops."""
    import multiprocessing as mp

    if mode == "os.fork()":
        return _fork_and_run(_subprocess_load_worker, args)
    if mode == "Popen":
        return _popen_and_run(args, str(attempt_dir), batch_num)

    timeout_s = float(os.environ.get('EASYICU_BATCH_TIMEOUT_SEC', '3600'))
    ctx = mp.get_context('fork' if hasattr(os, 'fork') else 'spawn')
    proc = ctx.Process(target=_subprocess_load_worker, args=(args,))
    proc.start()
    proc.join(timeout=timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        raise TimeoutError(f"worker timed out after {timeout_s:g}s")
    return proc.exitcode


def subprocess_batch_load(
    concepts: List[str],
    database: str,
    all_patient_ids: dict,
    batch_size: int,
    data_path: Optional[str] = None,
    verbose: bool = False,
    merge: bool = True,
    r_compatible: bool = True,
    dict_path=None,
    use_sofa2: bool = False,
    **kwargs,
) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    使用子进程隔离的分批加载。
    
    每个 batch 在独立子进程中运行，退出后内存完全归还 OS。
    结果通过临时 parquet 文件传递，避免 pickle 序列化开销。
    
    Args:
        concepts: 概念列表
        database: 数据库名称
        all_patient_ids: {'id_col': [id1, id2, ...]} 字典
        batch_size: 每批患者数
        其余参数同 load_concepts
    
    Returns:
        合并后的 DataFrame
    """
    import multiprocessing as mp

    from ..concept.errors import ConceptExtractionUnavailable

    id_col = list(all_patient_ids.keys())[0]
    ids = list(all_patient_ids.values())[0]
    total = len(ids)
    num_batches = (total + batch_size - 1) // batch_size
    
    easyicu_data_path = os.environ.get('EASYICU_DATA_PATH', '')
    absence_sink = kwargs.pop("_typed_absence_sink", None)
    cache_stats = extraction_cache_stats.get()

    # 检测是否在 daemon 进程中
    # daemon 进程不允许 mp.Process.start()，但 os.fork() 不受此限制
    _in_daemon = False
    try:
        _in_daemon = mp.current_process().daemon
    except Exception:
        pass
    mode = ("os.fork()" if hasattr(os, 'fork') else "Popen") if _in_daemon else "mp.Process"

    if verbose:
        logger.debug("🔄 Subprocess-isolated batching: %d patients, batch_size=%d, %d batches [%s]",
                     total, batch_size, num_batches, mode)

    temp_dir = Path(tempfile.mkdtemp(prefix='easyicu_batch_'))
    part_number = 1
    part_digits = max(4, len(str(total)))
    absence_receipts = []

    def load_batch(batch_num: int, batch_ids: list) -> None:
        nonlocal part_number
        # A failed worker can leave its own shards behind, even with a receipt.
        # Only validated attempts can move shards into the merge directory.
        with tempfile.TemporaryDirectory(dir=temp_dir) as attempt:
            attempt_dir = Path(attempt)
            output_prefix = attempt_dir / f"batch_{part_number:0{part_digits}d}"
            args = {
                'concepts': concepts,
                'patient_ids': {id_col: batch_ids},
                'database': database,
                'data_path': data_path,
                'output_prefix': str(output_prefix),
                'easyicu_data_path': easyicu_data_path,
                'r_compatible': r_compatible,
                'merge': merge,
                'dict_path': str(dict_path) if dict_path else None,
                'use_sofa2': use_sofa2,
                'load_kwargs': kwargs,
                'collect_typed_absences': absence_sink is not None,
            }
            if cache_stats is not None:
                args["unmapped_schemas"] = cache_stats.unmapped_schemas()
            try:
                exitcode = _run_batch_process(args, attempt_dir, batch_num, mode)
                if exitcode != 0:
                    raise RuntimeError(f"worker exited with code {exitcode}")

                receipt = Path(f"{output_prefix}.receipt.json")
                if not receipt.is_file():
                    raise ValueError("worker left no completion receipt")
                payload = json.loads(receipt.read_text(encoding="utf-8"))
                output_files = sorted(attempt_dir.glob("*.parquet"), key=lambda path: path.name)
                if not isinstance(payload, dict) or payload.get("shards") != [
                    path.name for path in output_files
                ]:
                    raise ValueError("worker output shards do not match its completion receipt")
                if any(
                    not path.is_file()
                    or not path.name.startswith(f"{output_prefix.name}.")
                    or (path.name == f"{output_prefix.name}.parquet") != merge
                    for path in output_files
                ):
                    raise ValueError("worker left an invalid output shard")
                if absence_sink is not None:
                    codes = payload.get("absences")
                    if not isinstance(codes, dict) or not all(
                        isinstance(code, str) for code in codes.values()
                    ):
                        raise ValueError("worker left no valid typed absence receipt")
            except (OSError, RuntimeError, ValueError, TypeError, AssertionError) as exc:
                raise ConceptExtractionUnavailable(
                    concept_id=", ".join(concepts), database=database,
                    stage="subprocess_batch_load", detail=f"batch {batch_num}: {exc}",
                ) from exc

            if verbose:
                if output_files:
                    file_mb = sum(path.stat().st_size for path in output_files) / 1024 / 1024
                    logger.debug(" ✅ (%.1fMB)", file_mb)
                else:
                    logger.debug(" ✅ (empty batch)")
            for path in output_files:
                path.replace(temp_dir / path.name)
            if absence_sink is not None:
                absence_receipts.append(codes)
            if cache_stats is not None:
                if "cache" in payload:
                    cache_stats.absorb_batch(payload["cache"])
                cache_stats.batches += 1
            part_number += 1

    try:
        for i in range(0, total, batch_size):
            batch_num = i // batch_size + 1
            batch_ids = ids[i:i + batch_size]
            if verbose:
                logger.debug("   📦 Batch %d/%d: %d patients (RSS: %.0fMB)...",
                             batch_num, num_batches, len(batch_ids), get_rss_mb())
            try:
                load_batch(batch_num, batch_ids)
            except ConceptExtractionUnavailable as exc:
                # One repair per failed batch: rerun its full scope in smaller
                # pieces, or repeat the single-stay load once.
                retry_size = (len(batch_ids) + 1) // 2
                logger.warning("%s; retrying with batch_size=%d", exc, retry_size)
                for start in range(0, len(batch_ids), retry_size):
                    load_batch(batch_num, batch_ids[start:start + retry_size])

        # 合并所有 batch 的结果
        if verbose:
            logger.debug("   📋 Merging batch results...")

        result = _merge_parquet_batches(str(temp_dir)) if any(temp_dir.glob('batch_*.parquet')) else pd.DataFrame()
        if absence_sink is not None:
            for codes in absence_receipts:
                absence_sink.observe(concepts, codes)

        if verbose:
            if isinstance(result, pd.DataFrame):
                logger.debug("   ✅ Merge done: %d rows, RSS: %.0fMB", len(result), get_rss_mb())
            else:
                total_rows = sum(len(df) for df in result.values())
                logger.debug("   ✅ Merge done: %d concepts / %d rows, RSS: %.0fMB",
                             len(result), total_rows, get_rss_mb())
        
        return result
    
    finally:
        # 清理临时文件
        import shutil
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass


# ============================================================
# 进程内分批（带 malloc_trim）  
# ============================================================

def inprocess_batch_load(
    loader,
    concepts: List[str],
    patient_ids: dict,
    batch_size: int,
    verbose: bool = False,
    memory_efficient: bool = False,
    **load_kwargs,
) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    进程内分批加载，每批间调用 gc + malloc_trim 回收碎片。
    
    适用于内存充裕的服务器（>32GB），碎片不会导致 OOM。
    比子进程方案快（无 fork/序列化开销），但碎片只能部分回收。
    
    Args:
        loader: BaseICULoader 实例
        concepts: 概念列表
        patient_ids: {'id_col': [id1, id2, ...]} 字典
        batch_size: 每批患者数
        verbose: 是否显示进度
        memory_efficient: 压缩数据类型
        **load_kwargs: 传递给 loader.load_concepts 的其余参数
    """
    id_col = list(patient_ids.keys())[0]
    ids = list(patient_ids.values())[0]
    total = len(ids)
    num_batches = (total + batch_size - 1) // batch_size
    
    if verbose:
        logger.debug("🔄 In-process batching: %d patients, batch_size=%d, %d batches",
                     total, batch_size, num_batches)
    
    buffered_batches: List[Union[pd.DataFrame, Dict[str, pd.DataFrame]]] = []
    buffered_mb = 0.0
    estimated_total_mb = 0.0
    representative_batch_mb = 0.0
    spill_dir: Optional[str] = None
    spill_batches = 0
    cache_stats = extraction_cache_stats.get()
    
    for i in range(0, total, batch_size):
        batch_num = i // batch_size + 1
        batch_ids = ids[i:i + batch_size]
        
        if verbose:
            rss = get_rss_mb()
            logger.debug("   📦 Batch %d/%d: %d patients (RSS: %.0fMB)...",
                         batch_num, num_batches, len(batch_ids), rss)
        
        # 清除上一轮的缓存
        loader.clear_cache()
        
        batch_result = loader.load_concepts(
            concepts=concepts,
            patient_ids={id_col: batch_ids},
            **load_kwargs,
        )
        if cache_stats is not None:
            cache_stats.batches += 1
        
        if spill_dir is None:
            if representative_batch_mb == 0.0:
                representative_batch_mb = _estimate_result_size_mb(batch_result)
                if representative_batch_mb > 0:
                    estimated_total_mb = representative_batch_mb * num_batches
            batch_result_mb = representative_batch_mb
        else:
            batch_result_mb = 0.0

        if isinstance(batch_result, pd.DataFrame) and len(batch_result) > 0:
            if verbose:
                logger.debug(" ✅ (%d rows)", len(batch_result))
        elif isinstance(batch_result, dict):
            if verbose:
                non_empty = 0
                for _v in batch_result.values():
                    _df = _v.data if hasattr(_v, 'data') and isinstance(_v.data, pd.DataFrame) else _v
                    if isinstance(_df, pd.DataFrame) and len(_df) > 0:
                        non_empty += len(_df)
                logger.debug(" ✅ (%d rows / %d concepts)", non_empty, len(batch_result))
        elif verbose:
            logger.debug(" ⚪ (empty)", )

        if spill_dir is None and _should_spill_inprocess_batches(
            memory_efficient=memory_efficient,
            num_batches=num_batches,
            estimated_total_mb=estimated_total_mb,
            buffered_mb=buffered_mb + batch_result_mb,
        ):
            spill_dir = tempfile.mkdtemp(prefix='easyicu_inprocess_')
            if verbose:
                logger.debug(" 💽 spill→disk[%s]", spill_dir)
            for buffered in buffered_batches:
                spill_batches += 1
                _write_batch_result_to_parquet(buffered, os.path.join(spill_dir, f'batch_{spill_batches:04d}'))
            buffered_batches.clear()
            buffered_mb = 0.0
            release_memory(aggressive=True)

        if spill_dir is not None:
            spill_batches += 1
            _write_batch_result_to_parquet(batch_result, os.path.join(spill_dir, f'batch_{spill_batches:04d}'))
            del batch_result
        elif (
            isinstance(batch_result, pd.DataFrame) and not batch_result.empty
        ) or isinstance(batch_result, dict):
            buffered_batches.append(batch_result)
            buffered_mb += batch_result_mb
        
        # 关键：释放碎片内存
        freed = release_memory()
        if verbose:
            logger.debug(" [freed %sMB, RSS: %.0fMB]", freed, get_rss_mb())
    
    if not buffered_batches and spill_dir is None:
        return pd.DataFrame()

    if spill_dir is not None:
        try:
            final = _merge_parquet_batches(spill_dir)
        finally:
            import shutil
            shutil.rmtree(spill_dir, ignore_errors=True)
        release_memory(aggressive=True)
        if verbose:
            if isinstance(final, pd.DataFrame):
                logger.debug("   ✅ Done (disk): %d rows, RSS: %.0fMB", len(final), get_rss_mb())
            else:
                total_rows = sum(len(df) for df in final.values())
                logger.debug("   ✅ Done (disk): %d concepts / %d rows, RSS: %.0fMB",
                             len(final), total_rows, get_rss_mb())
        return final

    final = _merge_buffered_batches(buffered_batches)
    del buffered_batches
    release_memory(aggressive=True)

    if verbose:
        if isinstance(final, pd.DataFrame):
            logger.debug("   ✅ Done: %d rows, RSS: %.0fMB", len(final), get_rss_mb())
        else:
            total_rows = sum(len(df) for df in final.values())
            logger.debug("   ✅ Done: %d concepts / %d rows, RSS: %.0fMB",
                         len(final), total_rows, get_rss_mb())

    return final


def inprocess_batch_load_streaming(
    loader,
    concepts: List[str],
    patient_batches,
    total_patients: int,
    batch_size: int,
    verbose: bool = False,
    memory_efficient: bool = False,
    **load_kwargs,
) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    流式分批加载，不预先物化全部 patient_ids。

    适用于全量 cohort：ID 批次直接从底层存储流出，避免先在 Python 中构造一个超大 ID 列表。
    """
    num_batches = max(1, (total_patients + batch_size - 1) // batch_size)

    if verbose:
        logger.debug("🔄 Streaming in-process batching: %d patients, batch_size=%d, %d batches",
                     total_patients, batch_size, num_batches)

    buffered_batches: List[Union[pd.DataFrame, Dict[str, pd.DataFrame]]] = []
    buffered_mb = 0.0
    estimated_total_mb = 0.0
    representative_batch_mb = 0.0
    spill_dir: Optional[str] = None
    spill_batches = 0
    cache_stats = extraction_cache_stats.get()

    for batch_num, patient_id_batch in enumerate(patient_batches, start=1):
        id_col = list(patient_id_batch.keys())[0]
        batch_ids = list(patient_id_batch.values())[0]

        if verbose:
            rss = get_rss_mb()
            logger.debug(
                "   📦 Batch %d/%d: %d patients (RSS: %.0fMB)...",
                batch_num, num_batches, len(batch_ids), rss,
            )

        loader.clear_cache()
        batch_result = loader.load_concepts(
            concepts=concepts,
            patient_ids={id_col: batch_ids},
            **load_kwargs,
        )
        if cache_stats is not None:
            cache_stats.batches += 1

        if spill_dir is None:
            if representative_batch_mb == 0.0:
                representative_batch_mb = _estimate_result_size_mb(batch_result)
                if representative_batch_mb > 0:
                    estimated_total_mb = representative_batch_mb * num_batches
            batch_result_mb = representative_batch_mb
        else:
            batch_result_mb = 0.0

        if isinstance(batch_result, pd.DataFrame) and len(batch_result) > 0:
            if verbose:
                logger.debug(" ✅ (%d rows)", len(batch_result))
        elif isinstance(batch_result, dict):
            if verbose:
                non_empty = sum(len(df) for df in batch_result.values() if isinstance(df, pd.DataFrame) and len(df) > 0)
                logger.debug(" ✅ (%d rows / %d concepts)", non_empty, len(batch_result))
        elif verbose:
            logger.debug(" ⚪ (empty)")

        if spill_dir is None and _should_spill_inprocess_batches(
            memory_efficient=memory_efficient,
            num_batches=num_batches,
            estimated_total_mb=estimated_total_mb,
            buffered_mb=buffered_mb + batch_result_mb,
        ):
            spill_dir = tempfile.mkdtemp(prefix='easyicu_streaming_')
            if verbose:
                logger.debug(" 💽 spill→disk[%s]", spill_dir)
            for buffered in buffered_batches:
                spill_batches += 1
                _write_batch_result_to_parquet(buffered, os.path.join(spill_dir, f'batch_{spill_batches:04d}'))
            buffered_batches.clear()
            buffered_mb = 0.0
            release_memory(aggressive=True)

        if spill_dir is not None:
            spill_batches += 1
            _write_batch_result_to_parquet(batch_result, os.path.join(spill_dir, f'batch_{spill_batches:04d}'))
            del batch_result
        elif (
            isinstance(batch_result, pd.DataFrame) and not batch_result.empty
        ) or isinstance(batch_result, dict):
            buffered_batches.append(batch_result)
            buffered_mb += batch_result_mb

        freed = release_memory()
        if verbose:
            logger.debug(" [freed %sMB, RSS: %.0fMB]", freed, get_rss_mb())

    if not buffered_batches and spill_dir is None:
        return pd.DataFrame()

    if spill_dir is not None:
        try:
            final = _merge_parquet_batches(spill_dir)
        finally:
            import shutil
            shutil.rmtree(spill_dir, ignore_errors=True)
        release_memory(aggressive=True)
        return final

    final = _merge_buffered_batches(buffered_batches)
    del buffered_batches
    release_memory(aggressive=True)
    return final


# --- Public cross-package alias (thin wrapper, no logic change) ---
# Private name kept for backward compatibility; cross-package callers must
# use the public name below.
ceil_div = _ceil_div


__all__ = [
    "ceil_div",
]
