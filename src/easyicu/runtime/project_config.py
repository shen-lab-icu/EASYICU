"""Project-level configuration for easyicu.

This module provides centralized configuration for:
- Data paths (production data)
- Default patient lists
- Common constants

Separates project/testing configuration from data source configuration (config.py).
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ============================================================================
# Environment Variables
# ============================================================================

# Allow override via environment variables
ENV_PROD_DATA = os.getenv('EASYICU_PROD_DATA')
ENV_PROD_DATA_EICU = os.getenv('EASYICU_PROD_DATA_EICU')
ENV_PROD_DATA_AUMC = os.getenv('EASYICU_PROD_DATA_AUMC')
ENV_PROD_DATA_HIRID = os.getenv('EASYICU_PROD_DATA_HIRID')
ENV_PROJECT_ROOT = os.getenv('EASYICU_PROJECT_ROOT')
ENV_WEB_UI_DISPLAY_TARGET = os.getenv('EASYICU_WEB_UI_DISPLAY_TARGET')

# ============================================================================
# Web UI Display Configuration
# ============================================================================

SUPPORTED_WEB_UI_DISPLAY_TARGETS = ("desktop", "responsive")


def normalize_web_ui_display_target(value: Optional[object] = None) -> str:
    """Return the supported Web UI display target.

    EasyICU is designed and QA'd desktop-first by default. ``responsive`` is
    retained for mobile/tablet fallbacks, but the product target remains the
    desktop app-like presentation unless explicitly overridden.
    """

    raw = str(value or "").strip().lower()
    if raw in SUPPORTED_WEB_UI_DISPLAY_TARGETS:
        return raw
    return "desktop"


DEFAULT_WEB_UI_DISPLAY_TARGET = normalize_web_ui_display_target(ENV_WEB_UI_DISPLAY_TARGET)

# ============================================================================
# Path Configuration
# ============================================================================

# Project root directory
if ENV_PROJECT_ROOT:
    PROJECT_ROOT = Path(ENV_PROJECT_ROOT)
else:
    # Default: parent directory of easyicu/src/easyicu
    PROJECT_ROOT = Path(__file__).parent.parent.parent

# Production data paths - use original raw data only.
# When the corresponding environment variable is absent the path stays
# unconfigured (None) instead of pointing at a host-specific absolute path.
# Actual use must go through get_data_path(), which raises a guidance error.
if ENV_PROD_DATA:
    PRODUCTION_DATA_PATH = Path(ENV_PROD_DATA)
else:
    PRODUCTION_DATA_PATH = None

PRODUCTION_DATA_EICU = Path(ENV_PROD_DATA_EICU) if ENV_PROD_DATA_EICU else None
PRODUCTION_DATA_AUMC = Path(ENV_PROD_DATA_AUMC) if ENV_PROD_DATA_AUMC else None
PRODUCTION_DATA_HIRID = Path(ENV_PROD_DATA_HIRID) if ENV_PROD_DATA_HIRID else None

# Output directories
OUTPUT_DIR = PROJECT_ROOT / "output"
CACHE_DIR = PROJECT_ROOT / ".cache"
LOGS_DIR = PROJECT_ROOT / "logs"

def ensure_project_dirs() -> None:
    """Create project output/cache/log directories for runtime workflows."""

    for directory in [OUTPUT_DIR, CACHE_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Default Patient IDs  
# ============================================================================

# Default patient IDs are public demo-database identifiers (MIMIC-IV demo
# v2.2, eICU-CRD demo v2.0.1), which also exist in the full releases.
# MIMIC-IV: stay_ids
DEFAULT_PATIENTS_MIIV = [30057454, 30101877, 30425410]

# eICU: patientunitstayid
DEFAULT_PATIENTS_EICU = [141764, 141765, 143870, 144815, 145427]

# AUMC: admissionid (loaded from the selected data on first use)
DEFAULT_PATIENTS_AUMC: Optional[List[int]] = None

# HiRID: patientid (to be extracted from production data)
DEFAULT_PATIENTS_HIRID: Optional[List[int]] = None

# Default (MIMIC-IV)
DEFAULT_PATIENTS = DEFAULT_PATIENTS_MIIV

# Single patient for quick debugging
DEBUG_PATIENT_MIIV = [30425410]
DEBUG_PATIENT_EICU = [141764]
DEBUG_PATIENT = DEBUG_PATIENT_MIIV

def _load_unique_ids(file_path: Path, column: str, limit: int) -> List[int]:
    if not file_path.exists():
        return []

    series = pd.read_parquet(file_path, columns=[column])[column].dropna()
    ids: List[int] = []
    for value in series:
        try:
            candidate = int(value)
        except (TypeError, ValueError):
            continue
        if candidate not in ids:
            ids.append(candidate)
            if len(ids) >= limit:
                break
    return ids

def _load_ids_for_database(database: str, data_path: Path, limit: int) -> List[int]:
    from ..storage_seal_publication import assert_roots_published

    # Bootstrap callers can request IDs before constructing a datasource.
    assert_roots_published([data_path])
    if database == "aumc":
        return _load_unique_ids(data_path / "admissions.parquet", "admissionid", limit)
    if database == "hirid":
        # 🔧 FIX: HiRID general_table 可能是 CSV 或 Parquet 格式
        general_path = data_path / "general_table.parquet"
        if not general_path.exists():
            general_path = data_path / "general_table.csv"
        return _load_unique_ids(general_path, "patientid", limit)
    return []

# ============================================================================
# Data Source Configuration
# ============================================================================

# Default data source name
DEFAULT_SOURCE = "miiv"

# Supported data sources
SUPPORTED_SOURCES = ["miiv", "eicu", "aumc", "hirid"]

# ============================================================================
# Concept Configuration
# ============================================================================

# Common vital sign concepts
VITAL_CONCEPTS = ["hr", "sbp", "dbp", "temp", "resp", "spo2"]

# Common lab concepts
LAB_CONCEPTS = ["wbc", "hgb", "plt", "crea", "bili", "lact"]

# SOFA component concepts
SOFA_CONCEPTS = ["sofa", "resp", "coag", "liver", "cardio", "cns", "renal"]

# SOFA2 component concepts (2025 definitions)
SOFA2_CONCEPTS = ["sofa2", "resp2", "coag2", "liver2", "cardio2", "cns2", "renal2"]

# Sepsis-3 concepts
SEPSIS3_CONCEPTS = ["susp_inf", "sofa", "sep3"]

# Sepsis-2 concepts (2025 definitions)
SEPSIS2_CONCEPTS = ["susp_inf", "sofa2", "sep2"]

# ============================================================================
# Time Configuration
# ============================================================================

# Default time windows (in hours)
DEFAULT_TIME_WINDOW = 24  # 24 hours
DEFAULT_INTERVAL = 1  # 1 hour intervals

# SOFA time window
SOFA_TIME_WINDOW = 24  # 24 hours from ICU admission

# Sepsis time window
SEPSIS_TIME_WINDOW = 48  # 48 hours for infection suspicion

# ============================================================================
# Logging Configuration
# ============================================================================

# Default log level
LOG_LEVEL = os.getenv('EASYICU_LOG_LEVEL', 'INFO')

# Enable verbose output
VERBOSE = os.getenv('EASYICU_VERBOSE', 'True').lower() in ('true', '1', 'yes')

# Validate fixed production paths only when explicitly requested. Most local
# workflows pass data paths through the web UI/API and should stay quiet on import.
AUTO_VALIDATE_PRODUCTION_PATHS = os.getenv('EASYICU_AUTO_VALIDATE_PROD_PATHS', 'False').lower() in ('true', '1', 'yes')

# Enable progress bars
SHOW_PROGRESS = os.getenv('EASYICU_PROGRESS', 'True').lower() in ('true', '1', 'yes')

# ============================================================================
# Performance Configuration
# ============================================================================

# Enable caching
ENABLE_CACHE = True

# Cache size limit (MB) - optimized for 16GB systems
CACHE_SIZE_LIMIT = int(os.getenv('EASYICU_CACHE_SIZE_MB', '0'))  # 0 = unlimited cache by default

# Auto-clear cache on startup - helps prevent stale data issues
# 🚀 性能优化：默认禁用自动缓存清除，避免每次导入都清除缓存
# 如需清除缓存，可设置环境变量 EASYICU_AUTO_CLEAR_CACHE=True 或调用 clear_cache()
AUTO_CLEAR_CACHE = os.getenv('EASYICU_AUTO_CLEAR_CACHE', 'False').lower() in ('true', '1', 'yes')

# Number of parallel workers - optimized for 16GB systems
MAX_WORKERS = int(os.getenv('EASYICU_MAX_WORKERS', '999'))  # Reduced from 4 to 2 for memory efficiency

# Chunk size for batch processing - optimized for 16GB systems
CHUNK_SIZE_STR = os.getenv('EASYICU_CHUNK_SIZE', 'None')
CHUNK_SIZE = int(CHUNK_SIZE_STR) if CHUNK_SIZE_STR != 'None' else None  # Reduced from 10000 to 5000

# Memory management settings
MEMORY_SAFETY_THRESHOLD = 0.8  # Use 80% of total memory as safety limit
MEMORY_WARNING_THRESHOLD = 0.7  # Warning at 70% memory usage
MEMORY_CLEANUP_THRESHOLD = 0.85  # Automatic cleanup at 85% memory usage

# Performance optimization flags
AUTO_OPTIMIZE_DTYPES = os.getenv('EASYICU_AUTO_OPTIMIZE_DTYPES', 'True').lower() in ('true', '1', 'yes')
ENABLE_MEMORY_MONITORING = os.getenv('EASYICU_ENABLE_MEMORY_MONITORING', 'True').lower() in ('true', '1', 'yes')
USE_CHUNKED_LOADING = os.getenv('EASYICU_USE_CHUNKED_LOADING', 'auto')  # auto, always, never

# ============================================================================
# Helper Functions
# ============================================================================

_PROD_PATH_ENV_HINT = {
    "miiv": "EASYICU_PROD_DATA",
    "eicu": "EASYICU_PROD_DATA_EICU",
    "aumc": "EASYICU_PROD_DATA_AUMC",
    "hirid": "EASYICU_PROD_DATA_HIRID",
}


def _require_production_path(database: str, path: Optional[Path]) -> Path:
    if path is not None:
        return path
    env_var = _PROD_PATH_ENV_HINT.get(database, "EASYICU_PROD_DATA")
    raise RuntimeError(
        f"Production data path for database '{database}' is not configured. "
        f"Set {env_var}=/path/to/{database} (or pass an explicit data_path) "
        "instead of relying on a host-specific default."
    )


def get_data_path(source: str = "production", database: str = "miiv") -> Path:
    """Get data path for specified database.

    Args:
        source: Data source type (only 'production' is supported)
        database: Database name ('miiv', 'eicu', 'hirid', 'aumc')

    Returns:
        Path to data directory

    Raises:
        RuntimeError: If the requested production path is not configured via
            its ``EASYICU_PROD_DATA*`` environment variable.

    Examples:
        >>> import os
        >>> os.environ["EASYICU_PROD_DATA"] = "/data/mimiciv/3.1"
        >>> get_data_path('production', 'miiv')
        PosixPath('/data/mimiciv/3.1')
    """
    if source != "production":
        raise ValueError(f"Only 'production' data source is supported, got: {source}")

    if database == "miiv":
        return _require_production_path(database, PRODUCTION_DATA_PATH)
    elif database == "eicu":
        return _require_production_path(database, PRODUCTION_DATA_EICU)
    elif database == "aumc":
        return _require_production_path(database, PRODUCTION_DATA_AUMC)
    elif database == "hirid":
        return _require_production_path(database, PRODUCTION_DATA_HIRID)
    else:
        raise ValueError(f"Unknown database: {database}")

def get_patient_ids(patient_set: str = "default", database: str = "miiv", data_path: Path = None) -> List[int]:
    """Get patient IDs for specified patient set and database.
    
    Args:
        patient_set: Patient set name ('default', 'debug', or number like '50')
        database: Database name ('miiv', 'eicu', 'hirid', 'aumc')
        data_path: Optional data path (will use get_data_path if not provided)
        
    Returns:
        List of patient subject_ids or stay_ids
        
    Examples:
        >>> get_patient_ids('default', 'miiv')
        [30057454 (from the public MIMIC-IV Clinical Database Demo 2.2), 30101877 (from the public MIMIC-IV Clinical Database Demo 2.2), 30425410 (from the public MIMIC-IV Clinical Database Demo 2.2)]
        >>> get_patient_ids('debug', 'eicu')
        [141764]
    """
    if data_path is None:
        data_path = get_data_path('production', database)
    else:
        data_path = Path(data_path)

    if patient_set == "default":
        if database == "miiv":
            return DEFAULT_PATIENTS_MIIV
        elif database == "eicu":
            return DEFAULT_PATIENTS_EICU
        elif database == "aumc":
            global DEFAULT_PATIENTS_AUMC
            if DEFAULT_PATIENTS_AUMC is None:
                DEFAULT_PATIENTS_AUMC = _load_ids_for_database(database, data_path, 3)
            if not DEFAULT_PATIENTS_AUMC:
                raise ValueError("Unable to load default AUMC admission IDs")
            return DEFAULT_PATIENTS_AUMC
        elif database == "hirid":
            global DEFAULT_PATIENTS_HIRID
            if DEFAULT_PATIENTS_HIRID is None:
                DEFAULT_PATIENTS_HIRID = _load_ids_for_database(database, data_path, 3)
            if not DEFAULT_PATIENTS_HIRID:
                raise ValueError("Unable to load default HiRID patient IDs")
            return DEFAULT_PATIENTS_HIRID
        else:
            return DEFAULT_PATIENTS
    elif patient_set == "debug":
        if database == "miiv":
            return DEBUG_PATIENT_MIIV
        elif database == "eicu":
            return DEBUG_PATIENT_EICU
        elif database in {"aumc", "hirid"}:
            ids = _load_ids_for_database(database, data_path, 1)
            if not ids:
                raise ValueError(f"Unable to load debug IDs for '{database}'")
            return ids
        else:
            return DEBUG_PATIENT
    elif patient_set.isdigit():
        # Load N patients from production data
        limit = int(patient_set)
        ids = _load_ids_for_database(database, data_path, limit)
        if not ids:
            raise ValueError(f"Unable to load {limit} patients for database '{database}'")
        return ids
    else:
        raise ValueError(f"Unknown patient set: {patient_set}")

def get_concepts(concept_group: str) -> List[str]:
    """Get concept list for specified group.
    
    Args:
        concept_group: Concept group name ('vitals', 'labs', 'sofa', 'sepsis3')
        
    Returns:
        List of concept names
        
    Examples:
        >>> get_concepts('vitals')
        ['hr', 'sbp', 'dbp', 'temp', 'resp', 'spo2']
        >>> get_concepts('sofa')
        ['sofa', 'resp', 'coag', 'liver', 'cardio', 'cns', 'renal']
    """
    concept_map = {
        'vitals': VITAL_CONCEPTS,
        'labs': LAB_CONCEPTS,
        'sofa': SOFA_CONCEPTS,
        'sofa2': SOFA2_CONCEPTS,
        'sepsis3': SEPSIS3_CONCEPTS,
        'sepsis2': SEPSIS2_CONCEPTS,
    }
    
    if concept_group not in concept_map:
        raise ValueError(f"Unknown concept group: {concept_group}")
    
    return concept_map[concept_group]

def print_config() -> None:
    """Log current configuration (for debugging).

    Examples:
        >>> print_config()
        (configuration is emitted via logging, not stdout)
    """
    logger.info("Pyricu Project Configuration")
    logger.info("=" * 50)
    logger.info("Project Root: %s", PROJECT_ROOT)
    logger.info("Production Data (MIMIC-IV): %s", PRODUCTION_DATA_PATH)
    logger.info("Production Data (eICU): %s", PRODUCTION_DATA_EICU)
    logger.info("Production Data (AUMC): %s", PRODUCTION_DATA_AUMC)
    logger.info("Production Data (HiRID): %s", PRODUCTION_DATA_HIRID)
    logger.info("Output Dir: %s", OUTPUT_DIR)
    logger.info("Cache Dir: %s", CACHE_DIR)
    logger.info("Logs Dir: %s", LOGS_DIR)
    logger.info("")
    logger.info("Default Patients (MIMIC-IV): %d patients", len(DEFAULT_PATIENTS_MIIV))
    logger.info("Default Patients (eICU): %d patients", len(DEFAULT_PATIENTS_EICU))
    logger.info("Default Source: %s", DEFAULT_SOURCE)
    logger.info("")
    logger.info("Cache Enabled: %s", ENABLE_CACHE)
    logger.info("Max Workers: %s", MAX_WORKERS)
    logger.info("Chunk Size: %s", CHUNK_SIZE)
    logger.info("Verbose: %s", VERBOSE)
    logger.info("=" * 50)

# ============================================================================
# Validation
# ============================================================================

def validate_paths(verbose: bool | None = None) -> bool:
    """Validate that production data paths exist.
    
    Returns:
        True if at least one production path exists, False otherwise
        
    Examples:
        >>> if validate_paths():
        ...     print("Production paths available")
    """
    valid = False
    if verbose is None:
        verbose = VERBOSE
    
    # Check production data paths (None means unconfigured via env)
    for db_name, db_path in [
        ("MIMIC-IV", PRODUCTION_DATA_PATH),
        ("eICU", PRODUCTION_DATA_EICU),
        ("AUMC", PRODUCTION_DATA_AUMC),
        ("HiRID", PRODUCTION_DATA_HIRID),
    ]:
        if db_path is not None and db_path.exists():
            valid = True
        elif verbose:
            if db_path is None:
                logger.info("Info: %s production data path not configured (set its EASYICU_PROD_DATA* env var)", db_name)
            else:
                logger.info("Info: %s production data path not found: %s", db_name, db_path)
    
    return valid

# Auto-validation is opt-in so importing easyicu does not print irrelevant
# production-server path warnings in local/UI extraction workflows.
if AUTO_VALIDATE_PRODUCTION_PATHS:
    validate_paths()

# ============================================================================
# Export all configuration
# ============================================================================

__all__ = [
    # Paths
    'PROJECT_ROOT',
    'PRODUCTION_DATA_PATH',
    'PRODUCTION_DATA_EICU',
    'PRODUCTION_DATA_AUMC',
    'PRODUCTION_DATA_HIRID',
    'OUTPUT_DIR',
    'CACHE_DIR',
    'LOGS_DIR',
    
    # Patient IDs
    'DEFAULT_PATIENTS',
    'DEFAULT_PATIENTS_MIIV',
    'DEFAULT_PATIENTS_EICU',
    'DEFAULT_PATIENTS_AUMC',
    'DEFAULT_PATIENTS_HIRID',
    'DEBUG_PATIENT',
    'DEBUG_PATIENT_MIIV',
    'DEBUG_PATIENT_EICU',
    
    # Data sources
    'DEFAULT_SOURCE',
    'SUPPORTED_SOURCES',
    
    # Concepts
    'VITAL_CONCEPTS',
    'LAB_CONCEPTS',
    'SOFA_CONCEPTS',
    'SOFA2_CONCEPTS',
    'SEPSIS3_CONCEPTS',
    'SEPSIS2_CONCEPTS',
    
    # Time configuration
    'DEFAULT_TIME_WINDOW',
    'DEFAULT_INTERVAL',
    'SOFA_TIME_WINDOW',
    'SEPSIS_TIME_WINDOW',
    
    # Logging
    'LOG_LEVEL',
    'VERBOSE',
    'AUTO_VALIDATE_PRODUCTION_PATHS',
    'SHOW_PROGRESS',
    
    # Performance
    'ENABLE_CACHE',
    'CACHE_SIZE_LIMIT',
    'MAX_WORKERS',
    'CHUNK_SIZE',
    'MEMORY_SAFETY_THRESHOLD',
    'MEMORY_WARNING_THRESHOLD',
    'MEMORY_CLEANUP_THRESHOLD',
    'AUTO_OPTIMIZE_DTYPES',
    'ENABLE_MEMORY_MONITORING',
    'USE_CHUNKED_LOADING',
    
    # Helper functions
    'ensure_project_dirs',
    'get_data_path',
    'get_patient_ids',
    'get_concepts',
    'print_config',
    'validate_paths',
]
