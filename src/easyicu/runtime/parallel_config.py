"""
智能并行配置模块

根据系统内存和CPU核心数自动调整并行加载策略。
用于代码端和Web端统一的并行配置。

Usage:
    from easyicu.runtime.parallel_config import get_parallel_config, ParallelConfig
    
    config = get_parallel_config()
    print(f"Max workers: {config.max_workers}")
    print(f"Buckets per batch: {config.buckets_per_batch}")
"""

import os
import logging
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Dict, Iterable, Optional

logger = logging.getLogger(__name__)

_HEAVY_CONCEPTS = {
    'sofa',
    'sofa2',
    'sofa_resp',
    'sep3',
    'sep3_sofa2',
    'kdigo_aki',
    'aki',
    'pafi',
    'safi',
}


@dataclass
class ParallelConfig:
    """并行配置类"""
    
    # 系统信息
    total_memory_gb: float  # 总内存 (GB)
    available_memory_gb: float  # 可用内存 (GB)
    cpu_count: int  # CPU 核心数
    
    # 并行策略
    max_workers: int  # 最大并行工作线程数
    buckets_per_batch: int  # 每批读取的分桶数
    memory_per_concept_mb: int  # 预估每个概念的内存占用 (MB)
    
    # 优化标志
    use_duckdb_aggregation: bool  # 是否使用DuckDB层聚合
    enable_concept_cache: bool  # 是否启用概念缓存
    
    @property
    def performance_tier(self) -> str:
        """返回性能等级描述"""
        if self.total_memory_gb >= 128:
            return "high-performance"
        elif self.total_memory_gb >= 64:
            return "server"
        elif self.total_memory_gb >= 32:
            return "workstation"
        elif self.total_memory_gb >= 16:
            return "standard"
        else:
            return "limited"


def get_system_memory(*, cgroup_root=None) -> tuple:
    """获取当前进程可实际使用的内存信息

    Returns:
        (total_memory_gb, available_memory_gb)

    ``psutil`` 在 Linux 容器或 systemd ``MemoryMax`` 中通常仍返回
    整台服务器的内存。这会让 14--16 GB 受限进程误选
    64 workers/8 buckets，虽然外层批大小已经正确识别 cgroup。
    并行策略必须与批策略共用同一个有效内存包络。
    macOS/Windows 上该 helper 自动回退到主机内存。
    """
    try:
        from .memory_manager import get_effective_memory_info

        info = get_effective_memory_info(cgroup_root=cgroup_root)
        return (
            info.effective_total_mb / 1024.0,
            info.effective_available_mb / 1024.0,
        )
    except Exception:
        # Keep the historical conservative fallback for minimal installations.
        return 16.0, 8.0


_CPU_CGROUP_ROOT = Path("/sys/fs/cgroup")
_CPU_CGROUP_MEMBERSHIP = Path("/proc/self/cgroup")


def _read_cpu_quota(directory: Path, *, unified: bool) -> Optional[int]:
    try:
        if unified:
            quota, period = (directory / "cpu.max").read_text(encoding="ascii").split()
            if quota == "max":
                return None
        else:
            quota = (directory / "cpu.cfs_quota_us").read_text(encoding="ascii")
            period = (directory / "cpu.cfs_period_us").read_text(encoding="ascii")
        numerator, denominator = int(quota), int(period)
        if numerator >= 0 and denominator > 0:
            return max(1, (numerator + denominator - 1) // denominator)
    except (OSError, ValueError):
        pass
    return None


def _cgroup_cpu_budget(count: int) -> int:
    try:
        membership = _CPU_CGROUP_MEMBERSHIP.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return count
    for line in membership.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, name = fields
        group = Path(name.lstrip("/"))
        if not name.startswith("/") or ".." in group.parts:
            continue
        unified = hierarchy == "0" and not controllers
        if unified:
            roots = (_CPU_CGROUP_ROOT,)
        elif "cpu" in controllers.split(","):
            roots = tuple(_CPU_CGROUP_ROOT / mount for mount in (
                controllers, "cpu", "cpu,cpuacct", "cpuacct,cpu",
            ))
        else:
            continue
        for root in dict.fromkeys(roots):
            for ancestor in (group, *group.parents):
                limit = _read_cpu_quota(root / ancestor, unified=unified)
                if limit is not None:
                    count = min(count, limit)
    return count


def get_cpu_count() -> int:
    """Return the logical CPUs usable by this process, including quota limits."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError, NotImplementedError):
        count = 0
    return _cgroup_cpu_budget(count or os.cpu_count() or 4)


def get_parallel_config(
    override_memory_gb: Optional[float] = None,
    override_workers: Optional[int] = None,
) -> ParallelConfig:
    """
    获取智能并行配置
    
    根据系统资源自动计算最优的并行策略。
    
    Args:
        override_memory_gb: 手动指定内存大小 (GB)，用于测试
        override_workers: 手动指定最大工作线程数
        
    Returns:
        ParallelConfig 配置对象
        
    Examples:
        # 自动检测
        config = get_parallel_config()
        
        # 手动指定 (用于测试或限制资源)
        config = get_parallel_config(override_memory_gb=8, override_workers=2)
    """
    # Env overrides so a memory-constrained host can cap the datasource bucket-scan
    # parallelism without a code change (workers are threads that each hold a
    # bucket's DataFrame, so this is the primary peak-RAM lever on a 16GB box for
    # very large cohorts like eICU). Explicit args still win over the env.
    if override_workers is None:
        _env_w = os.getenv('EASYICU_PARALLEL_MAX_WORKERS')
        if _env_w:
            try:
                override_workers = max(1, int(_env_w))
            except ValueError:
                pass
    if override_memory_gb is None:
        _env_m = os.getenv('EASYICU_OVERRIDE_MEMORY_GB')
        if _env_m:
            try:
                override_memory_gb = float(_env_m)
            except ValueError:
                pass

    # 获取系统信息
    total_mem, available_mem = get_system_memory()
    cpu_count = get_cpu_count()
    
    if override_memory_gb is not None:
        total_mem = override_memory_gb
        available_mem = override_memory_gb * 0.7  # 假设70%可用
    
    # 🚀 perf B6: parallel_config is cached globally on first import. If
    # the host happens to be under memory pressure when easyicu first
    # loads (e.g. concurrent data conversion is running), the original
    # formula `available_mem / 2` permanently capped workers to 1 for
    # the rest of the run. Floor available memory at half of total so a
    # transient low-availability moment doesn't poison the whole session.
    effective_mem_for_sizing = max(available_mem, total_mem * 0.5)
    memory_based_workers = max(1, int(effective_mem_for_sizing / 2))

    # 基于CPU的策略（不超过CPU核心数的一半，避免过度竞争）
    cpu_based_workers = max(1, cpu_count // 2)

    # 取较小值，确保不会OOM
    max_workers = min(memory_based_workers, cpu_based_workers)
    
    # 🚀 根据内存大小动态调整上限
    # 16GB及以下: 最多2个workers（全库实测的安全基线）
    # 16-32GB: 最多8个workers
    # 32GB: 最多16个workers
    # 64GB: 最多32个workers
    # 128GB+: 最多64个workers
    if total_mem >= 128:
        max_workers_limit = 64
    elif total_mem >= 64:
        max_workers_limit = 32
    elif total_mem >= 32:
        max_workers_limit = 16
    elif total_mem > 16:
        max_workers_limit = 8
    else:
        max_workers_limit = 2
    
    max_workers = min(max_workers, max_workers_limit)
    
    if override_workers is not None:
        max_workers = override_workers
    
    # 每批读取的分桶数
    # 16GB: 1个分桶/批
    # 32GB: 2个分桶/批
    # 64GB+: 4个分桶/批
    # 128GB+: 8个分桶/批
    if total_mem >= 128:
        buckets_per_batch = 8
    elif total_mem >= 64:
        buckets_per_batch = 4
    elif total_mem >= 32:
        buckets_per_batch = 2
    else:
        buckets_per_batch = 1
    
    # 每个概念的预估内存占用
    # 基于经验值：MIIV hr 约200MB，AUMC numericitems 约1GB
    if total_mem >= 64:
        memory_per_concept_mb = 500
    elif total_mem >= 32:
        memory_per_concept_mb = 300
    else:
        memory_per_concept_mb = 200
    
    # 是否启用DuckDB层聚合（始终启用，这是关键优化）
    use_duckdb_aggregation = True
    
    # 是否启用概念缓存（内存充足时启用）
    enable_concept_cache = available_mem >= 8
    
    config = ParallelConfig(
        total_memory_gb=total_mem,
        available_memory_gb=available_mem,
        cpu_count=cpu_count,
        max_workers=max_workers,
        buckets_per_batch=buckets_per_batch,
        memory_per_concept_mb=memory_per_concept_mb,
        use_duckdb_aggregation=use_duckdb_aggregation,
        enable_concept_cache=enable_concept_cache,
    )
    
    logger.info(
        f"🔧 Parallel configuration: {config.performance_tier} "
        f"(memory: {total_mem:.1f}GB, CPU: {cpu_count} cores, "
        f"workers: {max_workers}, buckets/batch: {buckets_per_batch})"
    )
    
    return config


def get_recommended_batch_size(
    config: Optional[ParallelConfig] = None,
    num_concepts: int = 1,
    database: str = 'miiv',
) -> int:
    """
    获取推荐的患者批处理大小
    
    用于内存受限环境下的分批处理。
    
    Args:
        config: 并行配置，如果为None则自动获取
        num_concepts: 要加载的概念数量
        database: 数据库类型
        
    Returns:
        推荐的 batch_size
    """
    if config is None:
        config = get_parallel_config()
    
    # 基础批大小
    # 根据 AGENTS.md: 12GB 内存上 30000 患者是安全上限
    if config.available_memory_gb >= 32:
        base_batch = 50000
    elif config.available_memory_gb >= 16:
        base_batch = 30000
    elif config.available_memory_gb >= 8:
        base_batch = 10000
    else:
        base_batch = 5000
    
    # 根据概念数量调整
    # 多个概念会增加内存占用
    concept_factor = max(0.3, 1.0 - (num_concepts - 1) * 0.1)
    
    # 某些数据库的数据量更大，需要更小的批次
    db_factors = {
        'aumc': 0.7,  # AUMC 行数多
        'hirid': 0.6,  # HiRID 高频数据
        'miiv': 1.0,
        'eicu': 1.2,  # eICU 相对较小
        'mimic': 1.0,
        'sic': 1.0,
    }
    db_factor = db_factors.get(database, 1.0)
    
    recommended = int(base_batch * concept_factor * db_factor)
    
    # 确保至少1000
    return max(1000, recommended)


def get_runtime_load_strategy(
    concepts: Optional[Iterable[str]] = None,
    *,
    num_patients: Optional[int] = None,
    chunk_size: Optional[int] = None,
    requested_concept_workers: Optional[int] = None,
    requested_parallel_workers: Optional[int] = None,
    requested_backend: Optional[str] = None,
    config: Optional[ParallelConfig] = None,
) -> Dict[str, object]:
    """Return a balanced runtime strategy for speed and memory.

    The policy is intentionally conservative on low-memory machines and more
    permissive on servers. Explicit user-provided worker/backend values always
    win over auto-tuning.
    """
    config = config or get_global_config()
    normalized = [str(name).lower() for name in (concepts or [])]
    num_concepts = max(1, len(normalized))
    heavy_request = any(name in _HEAVY_CONCEPTS for name in normalized)
    very_large_request = num_patients is not None and num_patients >= 5000
    available_mem = config.available_memory_gb
    cpu_count = max(1, config.cpu_count)

    if requested_concept_workers is not None:
        concept_workers = max(1, int(requested_concept_workers))
    else:
        if available_mem < 6:
            concept_cap = 1
        elif available_mem < 12:
            concept_cap = 2 if num_concepts >= 4 and not heavy_request else 1
        elif available_mem < 24:
            concept_cap = 2 if not heavy_request else 1
        elif heavy_request:
            concept_cap = 2
        else:
            concept_cap = min(3, max(2, cpu_count // 6))
        concept_workers = max(1, min(num_concepts, concept_cap, config.max_workers))

    chunking_active = chunk_size is not None or very_large_request
    if requested_parallel_workers is not None:
        parallel_workers = max(1, int(requested_parallel_workers))
    elif chunking_active:
        if available_mem < 8:
            parallel_cap = 1
        elif available_mem < 16:
            parallel_cap = 2
        elif available_mem < 32:
            parallel_cap = 2 if heavy_request else 3
        elif available_mem < 64:
            parallel_cap = 3 if heavy_request else 4
        else:
            parallel_cap = 4 if heavy_request else 6

        if heavy_request and very_large_request:
            if available_mem < 64:
                parallel_cap = min(parallel_cap, 2)
            else:
                parallel_cap = min(parallel_cap, 3)

        if concept_workers > 1:
            parallel_cap = max(1, parallel_cap - 1)
        if num_patients is not None:
            effective_chunk = max(1, int(chunk_size or get_recommended_batch_size(
                config=config,
                num_concepts=num_concepts,
            )))
            total_batches = max(1, ceil(num_patients / effective_chunk))
            parallel_workers = min(parallel_cap, total_batches)
        else:
            parallel_workers = parallel_cap
    else:
        parallel_workers = 1

    if requested_backend:
        backend = requested_backend
    else:
        if available_mem < 64 or heavy_request:
            backend = "thread"
        elif very_large_request and cpu_count >= 24 and config.performance_tier in {"server", "high-performance"}:
            backend = "process"
        else:
            backend = "thread"

    preserve_concept_cache = (
        config.enable_concept_cache
        and num_concepts > 1
        and not (heavy_request and available_mem < 12 and very_large_request)
    )

    return {
        "concept_workers": max(1, int(concept_workers)),
        "parallel_workers": max(1, int(parallel_workers)),
        "parallel_backend": backend,
        "preserve_concept_cache": bool(preserve_concept_cache),
        "heavy_request": heavy_request,
    }


# 全局配置缓存
_cached_config: Optional[ParallelConfig] = None


def get_global_config() -> ParallelConfig:
    """获取全局并行配置（带缓存）"""
    global _cached_config
    if _cached_config is None:
        _cached_config = get_parallel_config()
    return _cached_config


def reset_global_config():
    """重置全局配置缓存"""
    global _cached_config
    _cached_config = None
