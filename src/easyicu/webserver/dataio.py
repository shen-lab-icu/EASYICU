"""Local filesystem + data-folder inspection for the Data Extraction screen.

Two net-new capabilities the design mock did not have (it used hardcoded
``DETECTED`` data and a no-op Browse button):

- :func:`list_dir` — a server-side directory browser. A browser ``<input
  type=file>`` can only upload files, never enumerate the user's folders, so
  the local-first FastAPI process lists directories on demand for the picker.
- :func:`create_dir` — a local mkdir endpoint for picker destinations. Export
  destinations are folders on this machine; the UI should not require users to
  leave EasyICU just to create the parent folder.
- :func:`scan_path` — points the existing extraction logic at a folder and
  reports the database / layout / readiness. Uses the same pure readiness rules
  plus a light database heuristic (mirrors ``DataConverter._detect_database``
  without constructing one).

Everything runs locally; nothing is uploaded. Conversion is an SSE job that
drives ``DataConverter.convert_all(progress_callback=...)`` directly.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from easyicu.runtime import duckdb_spill
import csv
import hashlib
import heapq
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from easyicu.concept.export_metadata import (
    ExportMetadataError,
    build_export_file_metadata_binding,
    missing_primary_metadata_concepts,
)
from easyicu.concept.availability_signal import ConceptAvailabilityRecord
from easyicu.concept.errors import ConceptExtractionUnavailable
from easyicu.concept.minute_resolution import (
    SUBHOUR_MODULE_INTERVALS,
    resolution_summary,
    subhour_load_options,
)
from easyicu.concept_output_sources import (
    ConceptLoadPlan,
    ConceptLoadPlanError,
    compile_concept_load_plan,
)
from easyicu.databases import normalize_database_key
from easyicu.io.identity import read_identity_csv_header, resolve_identity_columns
from easyicu.export_publication import (
    REASON_IN_PROGRESS,
    UNPUBLISHED_CODE,
    INTEGRITY_VERIFIED,
    MEMBER_INTEGRITY_DECLARATION,
    MEMBER_INTEGRITY_KEY,
    ExportMemberIntegrityError,
    ExportMemberUnreadableError,
    NativeExportUnpublishedError,
    SourceReceiptInvalidError,
    begin_native_export,
    export_relative_path,
    finish_native_export,
    folder_unpublished_reason,
    integrity_status,
    load_published_manifest,
    member_digest_record,
    member_unreadable,
    refusal_message,
    require_listed_members_present,
    require_published_export_package,
    unpublished_reason,
    verify_member_integrity,
)
from easyicu.runtime.memory_manager import (
    ExtractionMemoryBudget,
    observe_extraction_cache,
    resolve_extraction_memory_budget,
)
from easyicu.outcome_availability import structural_outcome_unavailability
from easyicu.scores.aki_profiles import renal_bundle_column_unavailability
from easyicu.webserver import entity_ids as entity_id_contract
from easyicu.webserver import primary_cohort
from easyicu.webserver import state_paths
from easyicu.webserver.extraction_modules import minute_export_modules

# Core metadata tables per database — a folder that holds these (as parquet or
# csv) is recognised as that database. Mirrors check_data_status' core_tables.
_CORE_TABLES = {
    "miiv": ["icustays", "patients", "admissions"],
    "miii": ["icustays", "patients", "admissions"],
    "eicu": ["patient", "apachepatientresult"],
    "aumc": ["admissions", "drugitems"],
    "hirid": ["general_table", "observations"],
    "sicdb": ["cases", "data_float_h"],
}

_DB_LABELS = {
    "miiv": "MIMIC-IV",
    "eicu": "eICU-CRD",
    "aumc": "AmsterdamUMCdb",
    "hirid": "HiRID",
    "sicdb": "SICdb",
    "miii": "MIMIC-III",
}


def _database_label(db_key: str) -> str:
    """Surface label for a detected database; other keys use their profile.

    Detection can return keys the table above does not carry (a demo export's
    manifest declares ``eicu_demo``); those read as the packaged profile's
    display name instead of "Unknown".
    """

    label = _DB_LABELS.get(db_key)
    if label:
        return label
    from easyicu.databases.profiles import get_database_profile

    try:
        profile = get_database_profile(db_key)
    except KeyError:
        return "Unknown"
    return (f"{profile.display_name} v{profile.reference_release}"
            if profile.reference_release else profile.display_name)

_MODULE_MANIFESTS = ("easyicu_export_manifest.json", "_manifest.json")
_EXPORT_METADATA_FILES = {
    "feature_definitions.csv",
    "feature_definitions.json",
}
_NATIVE_EXPORT_SCHEMA_V2 = "easyicu_native_export_v2"
DEFAULT_OBSERVATION_WINDOW_HOURS = (
    primary_cohort.DEFAULT_OBSERVATION_WINDOW_HOURS
)
_WORKSPACE_SAMPLE_LIMIT = 500
_EXPORT_COHORT_SAMPLE_SEED = 42

_COHORT_PROGRESS_MESSAGES = {
    "normalizing": "Preparing cohort contract",
    "all_icu_ids": "Listing ICU stays",
    "all_icu_selected": "ICU denominator selected",
    "demographics_filter": "Applying demographic and stay filters",
    "demographics_selected": "Base cohort selected",
    "concept_prefilter": "Applying clinical concept prefilter",
    "concept_prefilter_selected": "Clinical concept prefilter complete",
    "icd_filter": "Applying ICD diagnosis filters",
    "icd_selected": "ICD diagnosis filters complete",
    "cohort_selected": "Cohort selected",
    "ready": "Cohort resolved",
}
_COHORT_PROGRESS_MESSAGES_ZH = {
    "normalizing": "准备队列条件",
    "all_icu_ids": "列出 ICU 住院",
    "all_icu_selected": "已确定 ICU 住院总数",
    "demographics_filter": "按人口学和住院条件筛选",
    "demographics_selected": "已确定基础队列",
    "concept_prefilter": "按临床指标预筛",
    "concept_prefilter_selected": "临床指标预筛完成",
    "icd_filter": "按 ICD 诊断筛选",
    "icd_selected": "ICD 诊断筛选完成",
    "cohort_selected": "已确定队列",
    "ready": "队列已就绪",
}


def _safe_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def list_dir(raw_path: Optional[str]) -> Dict[str, Any]:
    """List immediate sub-directories of ``raw_path`` for the folder picker.

    When ``raw_path`` is empty/None we start from the user's home and add
    common OS shortcuts that exist on the current machine.
    """
    from easyicu.webserver import hosted

    if hosted.is_hosted():
        roots = hosted.data_roots()
        start = raw_path or (str(roots[0]) if roots else "/")
        hosted.require_path(start)
        result = _list_dir(start)
        if not hosted.path_allowed(result.get("parent")):
            result["parent"] = None
        result["shortcuts"] = [{"name": root.name, "path": str(root)} for root in roots]
        return result
    return _list_dir(raw_path)


def _list_dir(raw_path: Optional[str]) -> Dict[str, Any]:
    from easyicu.webserver.hosted import path_allowed

    home = Path.home()

    if not raw_path:
        start = home
    else:
        start = Path(raw_path).expanduser()

    # Resolve symlinks where possible but never crash on a bad path.
    try:
        start = start.resolve()
    except OSError:
        pass

    if not _safe_dir(start):
        return {
            "ok": False,
            "error": "not_a_directory",
            "path": str(start),
            "parent": str(start.parent) if str(start) != str(start.parent) else None,
            "entries": [],
            "shortcuts": _shortcuts(home),
        }

    entries: List[Dict[str, Any]] = []
    try:
        for child in sorted(start.iterdir(), key=lambda p: p.name.lower()):
            if not path_allowed(child):
                continue
            if child.name.startswith("."):
                continue
            if not _safe_dir(child):
                continue
            # Cheap hints so the picker can flag likely data folders.
            has_csv = _has_glob(child, "*.csv") or _has_glob(child, "*.csv.gz")
            has_parquet = _has_glob(child, "*.parquet")
            entries.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "hint": "parquet" if has_parquet else ("csv" if has_csv else None),
                }
            )
    except PermissionError:
        return {
            "ok": False,
            "error": "permission_denied",
            "path": str(start),
            "parent": str(start.parent) if str(start) != str(start.parent) else None,
            "entries": [],
            "shortcuts": _shortcuts(home),
        }

    parent = str(start.parent) if str(start) != str(start.parent) else None
    return {
        "ok": True,
        "path": str(start),
        "parent": parent,
        "entries": entries,
        "shortcuts": _shortcuts(home),
    }


def create_dir(raw_path: Optional[str]) -> Dict[str, Any]:
    """Create a local directory for a folder picker destination.

    The operation is intentionally small and local-only: it never deletes or
    renames anything, and it fails if the requested path already exists as a
    file. ``parents=True`` lets the user create a nested export parent folder
    from the Web UI without switching to Finder or a shell.
    """
    from easyicu.webserver.hosted import is_hosted, require_path, unavailable

    if is_hosted():
        unavailable()
    require_path(raw_path)
    if not raw_path or not str(raw_path).strip():
        return {"ok": False, "error": "path_required"}

    target = Path(str(raw_path).strip()).expanduser()
    try:
        target = target.resolve(strict=False)
    except OSError:
        pass

    if target.exists() and not _safe_dir(target):
        return {
            "ok": False,
            "error": "path_exists_not_directory",
            "path": str(target),
        }

    created = not target.exists()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        return {
            "ok": False,
            "error": "permission_denied",
            "path": str(target),
            "parent": str(target.parent),
        }
    except OSError as exc:
        return {
            "ok": False,
            "error": "mkdir_failed",
            "message": str(exc),
            "path": str(target),
            "parent": str(target.parent),
        }

    return {
        "ok": True,
        "created": created,
        "path": str(target),
        "parent": str(target.parent) if str(target) != str(target.parent) else None,
        "shortcuts": _shortcuts(Path.home()),
    }


def _shortcuts(home: Path) -> List[Dict[str, str]]:
    out = [{"name": "Home", "path": str(home)}]
    volumes = Path("/Volumes")
    if _safe_dir(volumes):
        out.append({"name": "Volumes", "path": str(volumes)})
    return out


def _unpublished_export_error(
    path: Path, *, export_only: bool = False
) -> Optional[Dict[str, Any]]:
    """Refuse a folder an interrupted extraction or web export left behind.

    Its module files are raw, unpublished outputs (native ids, raw dtypes,
    rows outside the episode window), so no screen may treat it as data.
    ``export_only`` entry points require a published package outright; shared
    entry points also serve sources, recognised by their own preparation
    receipt (see ``export_publication.folder_unpublished_reason``).
    """
    if export_only:
        try:
            require_published_export_package(path)
            reason = None
        except NativeExportUnpublishedError as exc:
            reason = exc.reason
    else:
        from easyicu.api.extraction import EXTRACT_MODULES

        try:
            reason = folder_unpublished_reason(path, module_names=EXTRACT_MODULES)
        except SourceReceiptInvalidError as exc:
            return {
                "ok": False, "error": exc.code, "reason": exc.reason, "path": str(path),
                "ready": False,
                "privacy": {"raw_rows_read": False, "patient_identifiers_returned": False},
            }
    if reason is None:
        return None
    return {
        "ok": False,
        "error": UNPUBLISHED_CODE,
        "reason": reason,
        "path": str(path),
        "ready": False,
        "privacy": {"raw_rows_read": False, "patient_identifiers_returned": False},
    }


def _has_glob(path: Path, pattern: str) -> bool:
    try:
        return next(path.glob(pattern), None) is not None
    except OSError:
        return False


def _detect_database(path: Path) -> str:
    """Map the canonical schema-first identity to Web surface aliases."""
    from easyicu.databases.detection import (
        DatabaseDetectionError,
        detect_database_identity,
    )

    if any((path / name).exists() for name in _MODULE_MANIFESTS):
        from easyicu.research_agent.intake.export_package import inspect_export_layout

        # A validated export names its own database. Shared raw-table schemas
        # cannot distinguish a demo from its parent; intake also owns native
        # marker precedence when an older legacy marker remains in the folder.
        declared = inspect_export_layout(path)["database"]
        try:
            detected = detect_database_identity(database=declared)
        except ValueError as exc:
            raise DatabaseDetectionError(
                "database_detection_manifest_invalid",
                f"Unsupported database identity {declared!r} in the export manifest.",
                data_path=path,
            ) from exc
    else:
        detected = detect_database_identity(path, strict=False)
        from easyicu.webserver.demo_source_storage import verified_public_demo_raw

        official_demo = verified_public_demo_raw(path)
        if official_demo is not None:
            detected = official_demo.database
    return {"mimic": "miii", "sic": "sicdb"}.get(detected, detected)


#: Columns that appear in exactly one MIMIC generation.
_MIMIC_VERSION_MARKERS = {
    "miiv": ("stay_id", "anchor_year", "anchor_age"),
    "miii": ("icustay_id", "dob", "hadm_id_seq"),
}


def _detect_mimic_version_by_schema(path: Path) -> Optional[str]:
    """Tell MIMIC-III from MIMIC-IV by reading a table's column names.

    Filenames cannot do this — both generations ship ``icustays``,
    ``patients`` and ``admissions``. ``stay_id`` (MIMIC-IV) vs ``icustay_id``
    (MIMIC-III) can, and reading a parquet footer costs no row scan.
    """

    for table in ("icustays", "patients", "admissions"):
        columns = _peek_columns(path, table)
        if not columns:
            continue
        lowered = {str(col).lower() for col in columns}
        for db_key, markers in _MIMIC_VERSION_MARKERS.items():
            if lowered.intersection(markers):
                return db_key
    return None


def _peek_columns(path: Path, table: str) -> List[str]:
    """Read a table's column names without loading any rows."""

    for candidate in (path / f"{table}.parquet", path / table):
        try:
            if candidate.is_file():
                import pyarrow.parquet as pq

                return list(pq.read_schema(candidate).names)
            if candidate.is_dir():
                import pyarrow.parquet as pq

                shard = next(candidate.glob("*.parquet"), None)
                if shard is not None:
                    return list(pq.read_schema(shard).names)
        except Exception:
            continue

    csv_candidate = next(path.glob(f"{table}.csv*"), None)
    if csv_candidate is not None:
        try:
            import pandas as pd

            header = pd.read_csv(csv_candidate, nrows=0)
            return list(header.columns)
        except Exception:
            return []
    return []


def _member_refusal(exc: Exception, folder: Any = None) -> Dict[str, Any]:
    """A visible refusal for a damaged or unreadable export member."""
    raw_member = str(getattr(exc, "member", "") or "")
    member_path = Path(raw_member)
    if member_path.is_absolute() and folder:
        try:
            member_path = member_path.relative_to(Path(folder).absolute())
        except ValueError:
            pass
    # Unsafe manifest coordinates may be absolute, including on another OS.
    # Without a package-relative coordinate, expose only a stable short hash.
    if (member_path.is_absolute() or ".." in member_path.parts
            or "\\" in raw_member or "\x00" in raw_member
            or re.match(r"^[A-Za-z]:", raw_member)):
        member = "member-" + hashlib.sha256(raw_member.encode("utf-8")).hexdigest()[:12]
    else:
        member = member_path.as_posix() if raw_member else ""
    return {
        "ok": False, "error": exc.code, "reason": getattr(exc, "reason", exc.code),
        # The member's logical name only; host paths stay in the server log.
        "member": member,
        # Human text: exactly "integrity unrecorded · re-export to verify" when
        # no digest was ever recorded; never a host path.
        "message": refusal_message(exc),
        "export_path": export_relative_path(folder, member) if folder else member,
        "ready": False,
        "privacy": {"raw_rows_read": False, "patient_identifiers_returned": False},
    }


def _refuse_damaged_members(function):
    """Dict-returning entry points answer ``{ok: False, error: <code>}``.

    A truncated, corrupted or replaced export member (``export_member_unreadable``
    / ``export_member_integrity_failed``) becomes a visible refusal the screens
    already render, never an empty table, a zero count or an HTTP 500.
    """
    import functools

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            result = function(*args, **kwargs)
        except (ExportMemberIntegrityError, ExportMemberUnreadableError) as exc:
            folder = args[0] if args and isinstance(args[0], (str, Path)) else kwargs.get("path")
            return _member_refusal(exc, folder)
        # Visible, never silent: members whose manifest recorded no digests
        # are named (status + "integrity unrecorded · re-export to verify").
        if isinstance(result, dict) and isinstance(result.get("files"), list):
            statuses = [row.get("integrity") for row in result["files"]
                        if isinstance(row, dict) and row.get("integrity")]
            if statuses:
                result["member_integrity"] = integrity_status(statuses)
        return result

    return wrapper


def scan_path(raw_path: str, source_hint: Optional[str] = None) -> Dict[str, Any]:
    """Inspect a folder and report what extraction can do with it.

    Returns the shape the ``scanResultState`` screen renders:
    ``{ok, path, db, db_key, layout, source, tables, modules, ready, size_hint}``.
    ``source`` is one of ``prepared`` | ``module`` | ``raw`` (or ``unknown``).
    """
    from easyicu.webserver.hosted import require_path

    require_path(raw_path)
    path = Path(raw_path).expanduser()
    try:
        path = path.resolve()
    except OSError:
        pass

    if not _safe_dir(path):
        return {"ok": False, "error": "not_a_directory", "path": str(path)}
    unpublished = _unpublished_export_error(path)
    if unpublished is not None:
        return unpublished

    try:
        db_key = _detect_database(path)
    except (ValueError, OSError) as exc:
        if getattr(exc, "code", None) in {"export_member_integrity_failed",
                                          "export_member_unreadable"}:
            return _member_refusal(exc, path)
        return {
            "ok": False,
            "error": getattr(exc, "code", "export_layout_invalid"),
            "path": str(path),
            "candidates": list(getattr(exc, "candidates", ())),
            "ready": False,
            "privacy": {
                "raw_rows_read": False,
                "patient_identifiers_returned": False,
            },
        }
    db_label = _database_label(db_key)

    status = _check_data_status(path, db_key)
    parquet_count = status["parquet_count"]
    csv_count = status["csv_count"]
    ready = status["ready"]
    missing_tables = status["missing_tables"]

    is_module = any((path / name).exists() for name in _MODULE_MANIFESTS)
    source_data_path = ""

    if is_module:
        source = "module"
        layout = ["EasyICU module export", "EasyICU 模块导出"]
        from easyicu.research_agent.intake.export_package import (
            ExportPackageError, inspect_export_layout,
        )
        try:
            inspect_export_layout(path)
        except (ExportPackageError, ValueError, OSError) as exc:
            if getattr(exc, "code", None) in {"export_member_integrity_failed",
                                              "export_member_unreadable"}:
                # The same refusal as every other reader: exact human text,
                # path relative to the export root, no host path.
                return {**_member_refusal(exc, path), "source": "module"}
            return {"ok": False, "path": str(path), "source": "module", "ready": False,
                    "error": getattr(exc, "code", "export_layout_invalid"),
                    "privacy": {"raw_rows_read": False, "patient_identifiers_returned": False}}
        ready = True  # Layout only; scientific execution still requires sealed intake.
        tables = parquet_count + csv_count
        # An export cannot be extracted again: its cohort and features are
        # fixed. Name the source folder it was made from, when that folder is
        # still here, so a new cohort can start from the source data.
        source_data_path = _export_source_data_path(path)
    elif parquet_count > 0:
        source = "prepared"
        layout = ["Prepared (Parquet)", "已转换 (Parquet)"]
        tables = parquet_count
    elif csv_count > 0:
        source = "raw"
        layout = ["Raw CSV / CSV.GZ", "原始 CSV / CSV.GZ"]
        ready = False
        tables = csv_count
    else:
        return {
            "ok": False,
            "error": "unrecognized_folder",
            "path": str(path),
            "db": db_label,
            "db_key": db_key,
            "layout": ["No recognized ICU tables", "未识别到 ICU 数据表"],
            "source": "unknown",
            "tables": 0,
            "modules": 0,
            "ready": False,
            "missing_tables": missing_tables,
            "privacy": {
                "raw_rows_read": False,
                "patient_identifiers_returned": False,
            },
        }

    if db_key == "unknown":
        return {
            "ok": False,
            "error": "database_detection_unavailable",
            "path": str(path),
            "db": db_label,
            "db_key": db_key,
            "layout": layout,
            "source": source,
            "tables": tables,
            "modules": 0,
            "ready": False,
            "missing_tables": missing_tables,
            "privacy": {
                "raw_rows_read": False,
                "patient_identifiers_returned": False,
            },
        }

    # Honor an explicit user hint only when it does not contradict readiness.
    if source_hint in {"prepared", "module", "raw"} and source != "unknown":
        if source_hint == "raw" and parquet_count == 0:
            source = "raw"
            ready = False

    conversion_quality = _conversion_quality_for_path(path, require_record=source == "raw")
    ready = ready and conversion_quality["data_quality_status"] == "clean"
    result: Dict[str, Any] = {
        "ok": True,
        "path": str(path),
        "db": db_label,
        "db_key": db_key,
        "readiness_scope": "layout_only",
        "conversion_quality": conversion_quality,
        "layout": layout,
        "source": source,
        "tables": tables,
        "modules": _mappable_modules(),
        "ready": ready,
        "missing_tables": missing_tables,
        "privacy": {
            "raw_rows_read": False,
            "patient_identifiers_returned": False,
        },
    }
    if source == "raw":
        result["size_hint"] = _estimate_size(path)
    if source == "module" and source_data_path:
        result["source_data_path"] = source_data_path
    from easyicu.synthetic_source_provenance import source_fields
    result.update(source_fields(path))
    return result


def make_convert_runner(raw_path: str, database: str) -> Any:
    """Build a job runner that converts a raw folder to Parquet, emitting one
    progress event per file. Drives ``DataConverter.convert_all`` directly.
    convert_all is idempotent: already-converted files are skipped, so a re-run
    finishes fast."""

    from easyicu.webserver.hosted import is_hosted, require_path, unavailable

    if is_hosted():
        unavailable()
    require_path(raw_path)

    def runner(job: Any) -> Dict[str, Any]:
        if is_hosted():
            unavailable()
        require_path(raw_path)
        from easyicu.io.data_converter import ConversionStatus, ConversionStopped, DataConverter

        # Construction can raise ValueError on a bad path/database — let it
        # propagate so JobManager marks the job failed with the message.
        converter = DataConverter(data_path=raw_path, database=database, verbose=False)
        counts = {"converted": 0, "failed": 0, "skipped": 0}

        job.emit({"type": "start", "path": raw_path, "database": database})

        def cb(info: Dict[str, Any]) -> None:
            st = info.get("status")
            if st == ConversionStatus.FAILED:
                counts["failed"] += 1
            elif st == ConversionStatus.SKIPPED:
                counts["skipped"] += 1
            else:
                counts["converted"] += 1
            res = info.get("result") or {}
            job.emit(
                {
                    "type": "progress",
                    "current": info.get("current"),
                    "total": info.get("total"),
                    "file": info.get("file"),
                    "status": st,
                    "rows": res.get("row_count"),
                    "shards": res.get("shards"),
                    "error": res.get("error"),
                    "bad_rows_skipped": res.get("bad_rows_skipped", 0),
                    "data_quality_status": "partial" if res.get("bad_rows_skipped", 0) else "clean",
                    "counts": dict(counts),
                }
            )

        try:
            results = converter.convert_all(
                force=False,
                progress_callback=cb,
                should_stop=lambda: bool(getattr(job, "cancel_requested", False)),
            )
        except ConversionStopped as stopped:
            # JobManager records the job as cancelled; the folder is not
            # ready for analysis, and a re-run skips the finished files.
            finished = stopped.results
            return {
                "converted": sum(r.get("status") == ConversionStatus.COMPLETED for r in finished.values()),
                "failed": sum(r.get("status") == ConversionStatus.FAILED for r in finished.values()),
                "skipped": 0,
                "total_files": len(finished),
                "nothing_to_do": False,
                "cancelled_at": "conversion",
                "data_quality_status": "partial",
                "ready_for_analysis": False,
            }
        # Include cached conversion receipts too: no callback is emitted for an
        # entirely cached run, and skipped files can still contain dropped rows.
        if hasattr(converter, "get_conversion_status"):
            results = {**converter.get_conversion_status(), **results}
        quality = _conversion_quality(results)
        counts = {
            "converted": sum(r.get("status") == ConversionStatus.COMPLETED for r in results.values()),
            "failed": sum(r.get("status") == ConversionStatus.FAILED for r in results.values()),
            "skipped": sum(r.get("status") == ConversionStatus.SKIPPED for r in results.values()),
        }
        nothing = counts["converted"] == 0 and counts["failed"] == 0
        return {
            "converted": counts["converted"],
            "failed": counts["failed"],
            "skipped": counts["skipped"],
            "total_files": len(results),
            "nothing_to_do": nothing,
            **quality,
            "warnings": list(getattr(converter, "conversion_warnings", None) or ()),
        }

    return runner


def _conversion_quality(
    results: Mapping[str, Any], expected: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    bad_rows = 0
    incomplete = False
    done = {"completed", "skipped"}
    missing = sorted(
        key for key in (expected or ())
        if not (isinstance(results.get(key), Mapping) and results[key].get("status") in done)
    )
    incomplete = bool(missing)
    for result in results.values():
        if not isinstance(result, Mapping):
            raise ValueError("invalid conversion receipt")
        count = result.get("bad_rows_skipped", 0)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("invalid dropped-row count")
        bad_rows += count
        incomplete |= result.get("status") not in {"completed", "skipped"}
    partial = bad_rows > 0 or incomplete
    quality = {"bad_rows_skipped": bad_rows, "data_quality_status": "partial" if partial else "clean",
               "ready_for_analysis": not partial}
    if missing:
        quality["pending_tables"] = missing
    return quality


def _conversion_quality_for_path(path: Path, *, require_record: bool = False) -> Dict[str, Any]:
    receipt = path / ".easyicu_conversion_status.json"
    pending = path / ".easyicu_conversion_pending.json"
    expected: List[str] = []
    if pending.exists():
        # A started conversion that never finished (cancelled, crashed): the
        # receipts of the files that did finish cannot vouch for the rest.
        try:
            record = json.loads(pending.read_text(encoding="utf-8"))
            expected = record["expected"]
            if not isinstance(expected, list) or not all(isinstance(k, str) for k in expected):
                raise ValueError("invalid pending conversion record")
        except (ValueError, KeyError, TypeError, OSError):
            return {"bad_rows_skipped": None, "data_quality_status": "unknown", "ready_for_analysis": False}
    if not receipt.exists():
        if expected:
            return _conversion_quality({}, expected)
        if require_record:
            return {"bad_rows_skipped": None, "data_quality_status": "not_converted", "ready_for_analysis": False}
        return _conversion_quality({})
    try:
        results = json.loads(receipt.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("invalid conversion status")
        return _conversion_quality(results, expected)
    except (ValueError, OSError):
        return {"bad_rows_skipped": None, "data_quality_status": "unknown", "ready_for_analysis": False}


_EXPORT_EXT = {"csv": "csv", "excel": "xlsx", "parquet": "parquet"}
_EVENT_PRESENCE_MODULES = {"sepsis3_sofa1", "sepsis3_sofa2"}
_EXPOSURE_PRESENCE_MODULES = {
    "vasopressor",
    "vasopressors",
    "ventilation",
    "ventilator",
}
_PRESENCE_RATE_MODULES = _EVENT_PRESENCE_MODULES | _EXPOSURE_PRESENCE_MODULES


def _presence_rate_kind(module: object) -> str | None:
    normalized = str(module or "").strip().lower()
    if normalized in _EVENT_PRESENCE_MODULES:
        return "event_rate"
    if normalized in _EXPOSURE_PRESENCE_MODULES:
        return "exposure_rate"
    return None


def _is_presence_rate_module(module: object) -> bool:
    return _presence_rate_kind(module) is not None


_SUPPORTED_COHORT_PRESETS = set(primary_cohort.SUPPORTED_COHORT_PRESETS)


def normalize_export_cohort_preset(value: Any) -> str:
    """Return one canonical Data Extraction cohort preset or fail closed."""

    try:
        return primary_cohort.normalize_preset(value)
    except primary_cohort.PrimaryCohortContractError as exc:
        raise ExportCohortError(exc.code, exc.detail) from exc


_ICD_SUPPORTED_DATABASES = {"miiv", "mimic", "miii", "eicu"}
_CONCEPT_DERIVED_COHORTS = {
    "sepsis3": {
        "concepts": ["sep3_sofa2"],
        "positive": ["sep3_sofa2", "sep3", "sepsis3_sofa2"],
    },
    "aki": {
        "concepts": ["aki"],
        "positive": ["aki", "aki_stage"],
    },
    "ventilation": {
        "concepts": ["mech_vent", "vent_ind"],
        "positive": ["mech_vent", "vent_ind"],
    },
    "vasopressor": {
        "concepts": ["vaso_ind"],
        "positive": ["vaso_ind", "norepi60", "epi60", "dopa60", "dobu60"],
        "numeric_positive": [
            "norepi_rate",
            "norepi_equiv",
            "epi_rate",
            "dopa_rate",
            "dobu_rate",
        ],
    },
    "respiratory": {
        "concepts": ["adv_resp", "mech_vent", "vent_ind", "pafi", "safi"],
        "positive": ["adv_resp", "mech_vent", "vent_ind"],
        "thresholds": {"pafi": ("le", 300.0), "safi": ("le", 315.0)},
    },
}


def _choice_str(value: Any, allowed: Set[str], default: str) -> str:
    choice = str(value or "").strip()
    return choice if choice in allowed else default


def _choice_int(value: Any, allowed: Set[int], default: int) -> int:
    try:
        choice = int(float(value))
    except (TypeError, ValueError):
        return default
    return choice if choice in allowed else default


def _bool_choice(value: Any, default: bool = False) -> bool:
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


def _normalize_delta_function(value: Any) -> str:
    aliases = {
        "delta_cummin": "delta_cummin",
        "cumulative_minimum": "delta_cummin",
        "cumulative_minimum_within_si_window": "delta_cummin",
        "delta_start": "delta_start",
        "first_observed": "delta_start",
        "start_value": "delta_start",
        "delta_min": "delta_min",
        "sliding_minimum": "delta_min",
        "windowed_minimum": "delta_min",
    }
    return aliases.get(str(value or "").strip(), "delta_cummin")


def _normalize_sepsis_definition(value: Any) -> Dict[str, Any]:
    """Record Sepsis/SOFA detection parameters and runtime callback kwargs.

    The Web extraction contract is intentionally narrower than the lower-level
    callback signatures.  It locks the Sepsis-3 core definition to suspected
    infection plus a >=2 SOFA increase in the standard window.  The SOFA score
    source is owned by the selected modules (sep3_sofa2 / sep3_sofa1), not by a
    user-facing toggle.  The suspected-infection strategy is recorded as runtime
    metadata, but is not exposed as a review option: MIMIC-style sources have one
    ABX+sample timing chain, and the `icd_abx` value is accepted only for
    legacy/eICU-specific metadata.  The remaining user-facing audit choice is
    repeated-SI event selection.
    """
    raw = value if isinstance(value, dict) else {}
    profiles = {
        "selected_module_defaults": "module-specific SOFA source",
        "sofa2_primary": "SOFA-2",
        "sofa1_sensitivity": "SOFA-1",
        "dual_audit": "SOFA-2 + SOFA-1",
    }
    score_to_profile = {score: profile for profile, score in profiles.items()}
    implementation_profile = str(raw.get("implementation_profile") or "").strip()
    if implementation_profile not in profiles:
        implementation_profile = score_to_profile.get(
            str(raw.get("score_family") or "").strip(), "selected_module_defaults"
        )
    score_family = profiles[implementation_profile]

    raw_si = raw.get("suspected_infection")
    raw_si = raw_si if isinstance(raw_si, dict) else {}
    raw_sofa = raw.get("sofa_increase")
    raw_sofa = raw_sofa if isinstance(raw_sofa, dict) else {}

    si_aliases = {"antibiotic_and_sample": "and", "abx_sample": "and"}
    si_mode = str(raw_si.get("mode") or "auto").strip()
    si_mode = si_aliases.get(si_mode, si_mode)
    si_mode = _choice_str(si_mode, {"auto", "and", "icd_abx"}, "auto")
    abx_win_hours = 24
    samp_win_hours = 72
    abx_count_win_hours = 24
    abx_min_count = 1
    positive_cultures = False

    si_window_value = raw_sofa.get("si_window")
    if si_window_value is None:
        si_window_value = raw_sofa.get("si_event")
    si_window = _choice_str(str(si_window_value or "first"), {"first", "any"}, "first")
    window_before = 48
    window_after = 24
    delta_function = "delta_cummin"
    threshold = 2
    keep_components = False

    si_def = {
        "mode": si_mode,
        "abx_win_hours": abx_win_hours,
        "samp_win_hours": samp_win_hours,
        "abx_count_win_hours": abx_count_win_hours,
        "abx_min_count": abx_min_count,
        "positive_cultures_required": positive_cultures,
    }
    sofa_def = {
        "si_window": si_window,
        "window_before_si_hours": window_before,
        "window_after_si_hours": window_after,
        "delta_function": delta_function,
        "threshold": threshold,
        "keep_components": keep_components,
    }
    runtime_kwargs = {
        "si_mode": si_mode,
        "abx_win": f"{abx_win_hours}h",
        "samp_win": f"{samp_win_hours}h",
        "abx_count_win": f"{abx_count_win_hours}h",
        "abx_min_count": abx_min_count,
        "positive_cultures": positive_cultures,
        "si_window": si_window,
        "delta_fun": delta_function,
        "sofa_thresh": threshold,
        "si_lwr": f"{window_before}h",
        "si_upr": f"{window_after}h",
        "keep_components": keep_components,
    }

    return {
        "record_scope": str(
            raw.get("record_scope") or "metadata_current_runtime_defaults"
        )[:80],
        "runtime_profile": str(raw.get("runtime_profile") or "easyicu_ricu_default_v1")[
            :80
        ],
        "implementation_profile": implementation_profile,
        "score_family": score_family,
        "definition_locked": True,
        "suspected_infection": si_def,
        "sofa_increase": sofa_def,
        "runtime_kwargs": runtime_kwargs,
        "review_options": {
            "si_window": ["first", "any"],
        },
        "locked_core": {
            "suspected_infection_windows": "ABX->sample 24h; sample->ABX 72h",
            "sofa_window": "-48h/+24h",
            "delta_rule": "cumulative minimum within SI window",
            "sofa_threshold": "delta >= 2",
        },
    }


def _sepsis_runtime_kwargs(sepsis_definition: Any) -> Dict[str, Any]:
    if not isinstance(sepsis_definition, dict):
        return {}
    runtime_kwargs = sepsis_definition.get("runtime_kwargs")
    if isinstance(runtime_kwargs, dict):
        return dict(runtime_kwargs)
    normalized = _normalize_sepsis_definition(sepsis_definition)
    return dict(normalized.get("runtime_kwargs") or {})


class ExportCohortError(ValueError):
    """Raised when a user-requested extraction cohort cannot be applied honestly."""

    def __init__(self, error: str, detail: Optional[Dict[str, Any]] = None):
        self.error = error
        self.detail = {"error": error, **(detail or {})}
        super().__init__(error)


def _write_frame(df: Any, dest: Path, export_format: str) -> int:
    """Write a DataFrame to ``dest`` in the requested format; return row count."""
    rows = int(getattr(df, "shape", (0,))[0]) if df is not None else 0
    if export_format == "parquet":
        df.to_parquet(dest, index=False)
    elif export_format == "excel":
        df.to_excel(dest, index=False)  # needs openpyxl
    else:
        df.to_csv(dest, index=False)
    return rows


_standard_write_frame = _write_frame


def _safe_slug(value: Any, fallback: str = "export") -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "").strip().lower()).strip(
        "-._"
    )
    return slug[:64] or fallback


def _unique_child_dir(root: Path, name: str) -> Path:
    candidate = root / name
    if not candidate.exists():
        return candidate
    for i in range(2, 1000):
        alt = root / f"{name}-{i:03d}"
        if not alt.exists():
            return alt
    raise FileExistsError(f"could not create unique export folder under {root}")


def _resolve_export_out_dir(
    *,
    out_dir: Optional[str],
    database: str,
    export_format: str,
    create_run_subdir: bool,
) -> Path:
    # Without a folder the export stays in this server's state root, which
    # follows $EASYICU_HOME like the rest of EasyICU's state.
    root = (
        Path(out_dir).expanduser()
        if out_dir
        else (state_paths.state_root() / "exports")
    )
    from easyicu.webserver.hosted import require_instance_path

    require_instance_path(root)
    if not create_run_subdir:
        return root
    import time

    label = "easyicu_export_{stamp}_{database}_{fmt}".format(
        stamp=time.strftime("%Y%m%d_%H%M%S"),
        database=_safe_slug(database, "database"),
        fmt=_safe_slug(export_format, "format"),
    )
    return _unique_child_dir(root, label)


def _cohort_execution_readme_lines(record: Any) -> List[str]:
    if not isinstance(record, Mapping):
        return []
    lines = [
        f"- Scores: SOFA and SOFA-2 keep their own `{record.get('score_window_hours', '')} h` "
        "worst-value window; the observation window is not a scoring window"
    ]
    window = record.get("concept_cohort_window")
    if isinstance(window, Mapping):
        lines.insert(
            0,
            f"- Cohort rule: a stay enters on a positive `{window.get('definition', '')}` row "
            f"charted before hour `{window.get('window_end_hours', '')}` after ICU admission",
        )
    return lines


def _render_export_readme(
    manifest: Dict[str, Any],
    *,
    files: List[Dict[str, Any]],
    definition_files: Optional[List[Dict[str, Any]]] = None,
) -> str:
    cohort = manifest.get("cohort_contract") or {}
    report = manifest.get("cohort_report") or {}
    sepsis_def = cohort.get("sepsis_definition") if isinstance(cohort, dict) else None
    si_def = (
        sepsis_def.get("suspected_infection", {})
        if isinstance(sepsis_def, dict)
        else {}
    )
    sofa_def = (
        sepsis_def.get("sofa_increase", {}) if isinstance(sepsis_def, dict) else {}
    )
    modules = [f.get("module") for f in files if f.get("module")]
    concept_availability = manifest.get("concept_availability") or {}
    structurally_unavailable_count = int(
        concept_availability.get("structurally_unavailable_count") or 0
    )
    unique_modules = []
    for module in modules:
        if module not in unique_modules:
            unique_modules.append(module)
    definition_lines = []
    if isinstance(sepsis_def, dict):
        definition_lines = [
            f"- Sepsis runtime profile: `{sepsis_def.get('runtime_profile', '')}`",
            f"- Sepsis implementation profile: `{sepsis_def.get('implementation_profile', '')}`",
            f"- Sepsis score family: `{sepsis_def.get('score_family', '')}`",
            (
                "- Suspected infection: "
                f"`{si_def.get('mode', '')}`, ABX->sample `{si_def.get('abx_win_hours', '')}h`, "
                f"sample->ABX `{si_def.get('samp_win_hours', '')}h`, "
                f"ABX count `≥{si_def.get('abx_min_count', '')}/{si_def.get('abx_count_win_hours', '')}h`, "
                f"positive cultures `{si_def.get('positive_cultures_required', '')}`"
            ),
            (
                "- SOFA increase rule: "
                f"SI event `{sofa_def.get('si_window', '')}`, window `-{sofa_def.get('window_before_si_hours', '')}h/+{sofa_def.get('window_after_si_hours', '')}h`, "
                f"delta `{sofa_def.get('delta_function', '')}`, threshold `{sofa_def.get('threshold', '')}`, "
                f"keep components `{sofa_def.get('keep_components', '')}`"
            ),
            f"- Sepsis runtime kwargs: `{sepsis_def.get('runtime_kwargs', {})}`",
            f"- Definition note scope: `{sepsis_def.get('record_scope', '')}`",
        ]

    lines = [
        "# EasyICU Export",
        "",
        "This folder was generated locally by the EasyICU FastAPI web app.",
        "No patient rows are included in this README; row-level data are only in the exported module files in this folder.",
        "",
        "## Extraction summary",
        "",
        f"- Generated: `{manifest.get('generated', '')}`",
        f"- Database: `{manifest.get('database', '')}`",
        f"- Source path: `{manifest.get('data_path', '')}`",
        f"- Export format: `{manifest.get('format', '')}`",
        f"- Max patients requested: `{manifest.get('max_patients')}`",
        f"- Cohort preset: `{cohort.get('preset', '')}`",
        f"- Cohort selected: `{report.get('selected', report.get('cohort_size', ''))}`",
        f"- Observation window: `{cohort.get('observation_window_hours', '')} hours`",
        *_cohort_execution_readme_lines(manifest.get("cohort_execution")),
        f"- Modules: `{', '.join(unique_modules)}`",
        f"- Concepts selected: `{sum(int(f.get('concepts') or 0) for f in files)}`",
        f"- Structurally unavailable for this database: `{structurally_unavailable_count}` (listed with reason codes in `_manifest.json`)",
        *definition_lines,
        "",
        "## Reproducibility files",
        "",
        "- `_manifest.json` contains the machine-readable extraction contract, module files, row counts, and cohort report.",
        *(
            [
                "- The content-addressed column metadata sidecar binds each authorized physical output to its source concept, role, units, ranges, lineage, and derivation window."
            ]
            if isinstance(manifest.get("column_metadata"), dict)
            else []
        ),
        "- Each module file contains the extracted concept table for the same resolved cohort.",
        *(
            [
                "- `feature_definitions.json` and `feature_definitions.csv` contain the selected concept IDs, names, units, exported module files, and callback provenance.",
                "- Example definition row: `concept_id=age`, `module=demographics`, `unit=years`, `export_files=demographics.parquet`, `callback_import_path=easyicu.api.load_concepts`, `callback_project_ref=<local path omitted>`.",
                "- Raw table/column lineage is included only when declared by the catalog; otherwise `raw_metadata_status=not_declared_in_current_catalog` is used instead of guessing.",
            ]
            if definition_files
            else []
        ),
        "- This `README.md` is a human-readable summary of the same extraction contract.",
        "",
        "## Files",
        "",
    ]
    for f in files:
        lines.append(
            f"- `{f.get('file')}` — module `{f.get('module', '')}`, rows `{f.get('rows', '')}`"
        )
    for f in definition_files or []:
        lines.append(
            f"- `{f.get('file')}` — feature definition manifest, records `{f.get('records', '')}`"
        )
    metadata_descriptor = manifest.get("column_metadata")
    if isinstance(metadata_descriptor, dict) and metadata_descriptor.get("file"):
        lines.append(
            f"- `{metadata_descriptor.get('file')}` — typed physical-column metadata, records `{metadata_descriptor.get('record_count', '')}`"
        )
    lines.append("")
    from easyicu.synthetic_source_provenance import mark_report
    return mark_report("\n".join(lines), manifest.get("provenance"))


def _normalize_export_concepts(
    selected_modules: List[str],
    concepts: Any,
    catalog: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    """Resolve an optional UI concept selection to a module -> concept list.

    ``concepts`` may be omitted (all concepts in selected modules), a mapping
    keyed by module name, or a flat concept-id list. Invalid concept/module
    requests fail closed before any export files are written.
    """
    modules = [module for module in selected_modules if catalog.get(module)]
    module_set = set(modules)
    if concepts is None:
        return {module: list(catalog[module]) for module in modules}

    selected: Dict[str, List[str]] = {module: [] for module in modules}
    invalid: List[str] = []

    if isinstance(concepts, dict):
        for module, raw_values in concepts.items():
            module_key = str(module)
            if module_key not in module_set:
                invalid.append(module_key)
                continue
            allowed = set(catalog[module_key])
            if raw_values is None:
                selected[module_key] = list(catalog[module_key])
                continue
            if not isinstance(raw_values, list):
                invalid.append(f"{module_key}:not_a_list")
                continue
            seen: Set[str] = set()
            for value in raw_values:
                concept = str(value)
                if concept not in allowed:
                    invalid.append(f"{module_key}:{concept}")
                    continue
                if concept not in seen:
                    selected[module_key].append(concept)
                    seen.add(concept)
    elif isinstance(concepts, list):
        concept_to_module = {
            concept: module for module in modules for concept in catalog.get(module, [])
        }
        for value in concepts:
            concept = str(value)
            module = concept_to_module.get(concept)
            if not module:
                invalid.append(concept)
                continue
            if concept not in selected[module]:
                selected[module].append(concept)
    else:
        raise ExportCohortError(
            "invalid_concept_selection",
            {"detail": "concepts must be a module mapping or a flat concept list"},
        )

    if invalid:
        raise ExportCohortError(
            "invalid_selected_concepts",
            {"invalid": invalid[:20], "invalid_count": len(invalid)},
        )

    selected = {module: ids for module, ids in selected.items() if ids}
    if not selected:
        raise ExportCohortError(
            "no_selected_concepts",
            {"modules": modules},
        )
    return selected


def _feature_definition_payload(
    *,
    database: str,
    data_path: str,
    export_path: Path,
    concept_plan: Dict[str, List[str]],
    files: List[Dict[str, Any]],
    api_module: Any,
    unavailable_concepts: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a metadata-only definition manifest for selected concepts."""
    from easyicu.concept.catalog import (
        COMPOSITE_CONCEPT_OUTPUT_SOURCES,
        CONCEPT_DESCRIPTIONS,
        CONCEPT_DICTIONARY,
        CONCEPT_GROUP_NAMES,
    )

    project_path = Path(__file__).resolve().parents[3]
    callback = getattr(api_module, "load_concepts", None)
    callback_module = sys.modules.get(getattr(callback, "__module__", ""))
    callback_source = Path(
        getattr(callback_module, "__file__", getattr(api_module, "__file__", ""))
    ).resolve()
    data_source_ref = _shareable_path_reference(data_path)
    export_ref = _shareable_path_reference(export_path)
    callback_source_ref = _shareable_path_reference(
        callback_source, relative_to=project_path
    )
    project_ref = _shareable_project_reference(project_path)
    file_by_module: Dict[str, List[str]] = {}
    for item in files:
        module = str(item.get("module") or "")
        file_name = str(item.get("file") or "")
        if module and file_name:
            file_by_module.setdefault(module, []).append(file_name)

    unavailable_by_concept = {
        str(item.get("concept_id")): dict(item)
        for item in (unavailable_concepts or ())
        if item.get("concept_id")
    }
    records: List[Dict[str, Any]] = []
    for module, concept_ids in concept_plan.items():
        group_en, group_zh = CONCEPT_GROUP_NAMES.get(module, (module, module))
        for concept_id in concept_ids:
            name_en, name_zh, unit = CONCEPT_DICTIONARY.get(
                concept_id, (concept_id, concept_id, "")
            )
            desc_en, desc_zh = CONCEPT_DESCRIPTIONS.get(concept_id, ("", ""))
            derived_output_source = COMPOSITE_CONCEPT_OUTPUT_SOURCES.get(concept_id)
            unavailable = unavailable_by_concept.get(concept_id)
            records.append(
                {
                    "database": database,
                    "concept_id": concept_id,
                    "name_en": name_en,
                    "name_zh": name_zh,
                    "unit": unit,
                    "module": module,
                    "module_name_en": group_en,
                    "module_name_zh": group_zh,
                    "description_en": desc_en,
                    "description_zh": desc_zh,
                    "availability": (
                        unavailable
                        if unavailable is not None
                        else {
                            "concept_id": concept_id,
                            "module": module,
                            "database": database,
                            "status": "selected_for_export",
                            "reason_code": None,
                            "supported_databases": [],
                        }
                    ),
                    "source": {
                        "data_source_ref": data_source_ref,
                        "export_ref": export_ref,
                        "export_files": file_by_module.get(module, []),
                        "raw_tables": [],
                        "raw_columns": [],
                        "raw_metadata_status": "not_declared_in_current_catalog",
                        "local_path_policy": "absolute_paths_omitted_from_shareable_manifest",
                        "note": (
                            "EasyICU resolves raw database tables inside concept "
                            "callbacks. This manifest records the selected concept "
                            "metadata, exported module files, and callback "
                            "provenance; raw table/column lineage is only populated "
                            "when declared by the catalog."
                        ),
                    },
                    "callback": {
                        "import_path": "easyicu.api.load_concepts",
                        "function": "load_concepts",
                        "source_module_file": callback_source_ref["hint"],
                        "source_file_ref": callback_source_ref,
                        "project_ref": project_ref,
                        "module_callback": derived_output_source,
                        "call_signature": (
                            "load_concepts(concept_ids, patient_ids=resolved_cohort, "
                            "database=database, data_path=data_path, use_sofa2=..., "
                            "merge=True, **cohort_runtime_kwargs)"
                        ),
                    },
                }
            )

    return {
        "schema_version": "easyicu_feature_definitions_v1",
        "database": database,
        "data_source_ref": data_source_ref,
        "export_ref": export_ref,
        "record_count": len(records),
        "raw_lineage_scope": "catalog_metadata_plus_callback_provenance",
        "local_path_policy": "absolute_paths_omitted_from_shareable_feature_definitions",
        "records": records,
    }


def _shareable_path_reference(
    path_like: str | Path, *, relative_to: Path | None = None
) -> Dict[str, Any]:
    raw = str(path_like or "")
    path = Path(raw) if raw else Path("")
    hint = path.name if raw else ""
    if raw and relative_to is not None:
        try:
            hint = str(path.resolve().relative_to(relative_to.resolve()))
        except Exception:
            pass
    return {
        "hint": hint,
        "sha256_12": (
            hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12] if raw else ""
        ),
        "absolute_path_omitted": bool(raw and path.is_absolute()),
    }


def _shareable_project_reference(project_path: Path) -> Dict[str, Any]:
    """Return stable public provenance for an EasyICU source checkout."""
    ref = _shareable_path_reference(project_path)
    # Checkouts and worktrees may have arbitrary directory names. Do not leak
    # that local name into an otherwise shareable manifest.
    ref["hint"] = "EASYICU"
    return ref


def _format_shareable_path_reference(ref: Any) -> str:
    if not isinstance(ref, dict):
        return ""
    hint = str(ref.get("hint") or "")
    digest = str(ref.get("sha256_12") or "")
    if hint and digest:
        return f"{hint}#{digest}"
    return hint or digest


def _write_feature_definition_files(
    out: Path, payload: Dict[str, Any]
) -> List[Dict[str, Any]]:
    json_name = "feature_definitions.json"
    csv_name = "feature_definitions.csv"
    (out / json_name).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fieldnames = [
        "database",
        "module",
        "module_name_en",
        "module_name_zh",
        "concept_id",
        "name_en",
        "name_zh",
        "unit",
        "export_files",
        "raw_tables",
        "raw_columns",
        "raw_metadata_status",
        "data_source_ref",
        "export_ref",
        "local_path_policy",
        "callback_import_path",
        "callback_function",
        "callback_source_module_file",
        "callback_source_file_ref",
        "callback_project_ref",
        "module_callback",
        "description_en",
        "description_zh",
    ]
    with (out / csv_name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in payload.get("records", []):
            source = record.get("source") or {}
            callback = record.get("callback") or {}
            writer.writerow(
                {
                    "database": record.get("database", ""),
                    "module": record.get("module", ""),
                    "module_name_en": record.get("module_name_en", ""),
                    "module_name_zh": record.get("module_name_zh", ""),
                    "concept_id": record.get("concept_id", ""),
                    "name_en": record.get("name_en", ""),
                    "name_zh": record.get("name_zh", ""),
                    "unit": record.get("unit", ""),
                    "export_files": ";".join(source.get("export_files") or []),
                    "raw_tables": ";".join(source.get("raw_tables") or []),
                    "raw_columns": ";".join(source.get("raw_columns") or []),
                    "raw_metadata_status": source.get("raw_metadata_status", ""),
                    "data_source_ref": _format_shareable_path_reference(
                        source.get("data_source_ref")
                    ),
                    "export_ref": _format_shareable_path_reference(
                        source.get("export_ref")
                    ),
                    "local_path_policy": source.get("local_path_policy", ""),
                    "callback_import_path": callback.get("import_path", ""),
                    "callback_function": callback.get("function", ""),
                    "callback_source_module_file": callback.get(
                        "source_module_file", ""
                    ),
                    "callback_source_file_ref": _format_shareable_path_reference(
                        callback.get("source_file_ref")
                    ),
                    "callback_project_ref": _format_shareable_path_reference(
                        callback.get("project_ref")
                    ),
                    "module_callback": callback.get("module_callback") or "",
                    "description_en": record.get("description_en", ""),
                    "description_zh": record.get("description_zh", ""),
                }
            )

    return [
        {
            "file": json_name,
            "kind": "feature_definitions",
            "records": payload.get("record_count", 0),
            **member_digest_record(out / json_name),
        },
        {
            "file": csv_name,
            "kind": "feature_definitions_csv",
            "records": payload.get("record_count", 0),
            **member_digest_record(out / csv_name),
        },
    ]


def _build_export_file_metadata_binding(
    *,
    relative_path: str,
    module: str,
    frame: Any,
    concept_ids: Sequence[str],
    database: str,
    database_class_prefixes: Sequence[str],
    dictionary: Any,
):
    """Bind producer-owned physical outputs to typed metadata exactly once."""

    try:
        return build_export_file_metadata_binding(
            relative_path=relative_path,
            module=module,
            frame=frame,
            concept_ids=concept_ids,
            database=database,
            database_class_prefixes=database_class_prefixes,
            dictionary=dictionary,
        )
    except ExportMetadataError as exc:
        raise ExportCohortError(exc.error, exc.detail) from exc


def _missing_primary_metadata_concepts(
    *,
    concept_plan: Dict[str, List[str]],
    file_bindings: Sequence[Any],
) -> List[str]:
    """Return selected concepts without one unambiguous typed primary column."""

    return missing_primary_metadata_concepts(
        concept_plan=concept_plan,
        file_bindings=file_bindings,
    )


def _classify_structurally_unavailable_concepts(
    *,
    concepts: Sequence[str],
    concept_plan: Dict[str, List[str]],
    database: str,
    published_columns: Sequence[str] = (),
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Separate owner-confirmed cross-database gaps from unexplained outputs.

    ``published_columns`` are the columns the export wrote; the AKI owner reads
    them to tell which adapter branch ran.
    """

    module_by_concept = {
        concept: module
        for module, module_concepts in concept_plan.items()
        for concept in module_concepts
    }
    unavailable: List[Dict[str, Any]] = []
    unexplained: List[str] = []
    for concept in concepts:
        # Two owners can explain a structural gap: the outcome authority for
        # fixed-horizon endpoints, and the AKI profile registry for the renal
        # bundle's source-native layer, whose shape follows each database's
        # pinned upstream implementation.  Neither may explain the other's
        # concepts, and an unexplained gap stays a loud export failure.
        outcome = structural_outcome_unavailability(concept, database)
        if outcome is not None:
            unavailable.append(
                {
                    "concept_id": outcome.concept_id,
                    "module": module_by_concept.get(outcome.concept_id),
                    "database": outcome.database,
                    "status": "structurally_unavailable",
                    "reason_code": outcome.reason_code,
                    "supported_databases": list(outcome.supported_databases),
                }
            )
            continue
        renal = renal_bundle_column_unavailability(
            concept, database, published_columns=published_columns
        )
        if renal is not None:
            receipt = {
                "concept_id": renal.concept_id,
                "module": module_by_concept.get(renal.concept_id),
                "database": renal.database,
                "status": "structurally_unavailable",
                "reason_code": renal.reason_code,
                "supported_databases": list(renal.supported_databases),
                "source_native_profile": renal.profile_id,
                "source_native_output_kind": renal.output_kind,
            }
            if renal.source_native_mode is not None:
                receipt["source_native_mode"] = renal.source_native_mode
            unavailable.append(receipt)
            continue
        unexplained.append(concept)
    return unavailable, unexplained


def _coerce_int(
    value: Any,
    default: int,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    try:
        out = int(float(value))
    except (TypeError, ValueError):
        out = default
    if min_value is not None:
        out = max(min_value, out)
    if max_value is not None:
        out = min(max_value, out)
    return out


def _split_icd_tokens(raw: Any) -> List[str]:
    return list(primary_cohort.normalize_diagnosis_tokens(raw))


def _normalize_export_cohort(cohort: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    raw = cohort if isinstance(cohort, dict) else {}
    try:
        normalized = primary_cohort.normalize_execution_cohort(raw)
    except primary_cohort.PrimaryCohortContractError as exc:
        raise ExportCohortError(exc.code, exc.detail) from exc
    return {
        **normalized,
        "sepsis_definition": _normalize_sepsis_definition(raw.get("sepsis_definition")),
    }


def _database_for_patient_filter(database: str) -> str:
    # Official demos share their parent's table layout. Adapt only this
    # filter boundary; the loader and export manifest retain the demo identity.
    if database == "eicu_demo":
        return "eicu"
    if database == "mimic_demo":
        return "mimic"
    if database == "sicdb":
        return "sic"
    if database == "miii":
        return "mimic"
    return database


def _find_table_file(root: Path, table_names: List[str]) -> Optional[Path]:
    from easyicu.storage_seal_publication import assert_roots_published

    assert_roots_published([root])
    suffixes = (".parquet", ".csv", ".csv.gz")
    for table in table_names:
        for suffix in suffixes:
            direct = root / f"{table}{suffix}"
            if direct.exists():
                return direct
            try:
                for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
                    if not child.is_dir():
                        continue
                    nested = child / f"{table}{suffix}"
                    if nested.exists():
                        return nested
            except OSError:
                continue
    return None


def _read_table_columns(
    path: Path, columns: List[str], *, mimic3_table: Optional[str] = None,
    preserve_icd_codes: bool = False,
) -> Any:
    import pandas as pd

    parquet = path.suffix == ".parquet"
    if mimic3_table is not None:
        present = _read_columns(path) if parquet else read_identity_csv_header(path)
        physical = resolve_identity_columns(present, columns, table=mimic3_table)
    else:
        present = set(_read_columns(path))
        physical = {name: name for name in columns if name in present}
    wanted = list(physical.values()) or None
    if parquet:
        frame = pd.read_parquet(path, columns=wanted)
    else:
        code_columns = {
            physical[name]: "string"
            for name in ("icd9code", "icd_code", "icd9_code")
            if preserve_icd_codes and name in physical
        }
        frame = pd.read_csv(path, usecols=wanted, dtype=code_columns or None)
    if mimic3_table is not None:
        frame = frame.rename(columns={name: logical for logical, name in physical.items()})
    return frame


def _read_icd_columns(
    path: Path, columns: List[str], *, mimic3_table: Optional[str] = None,
) -> Any:
    """Keep source code text intact, including leading zeroes in CSV files."""
    return _read_table_columns(
        path, columns, mimic3_table=mimic3_table, preserve_icd_codes=True,
    )


def _normal_text_series(series: Any) -> Any:
    return (
        series.fillna("")
        .astype(str)
        .str.upper()
        .str.replace(".", "", regex=False)
        .str.strip()
    )


def _require_recorded_diagnosis(
    candidate_ids: Optional[Set[Any]], known_ids: Set[Any], *, database: str,
) -> None:
    """A stay without a recorded code has unknown, not negative, status."""
    if candidate_ids is None:
        return
    missing = candidate_ids - known_ids
    if missing:
        raise ExportCohortError(
            "icd_diagnosis_status_unknown",
            {"database": database, "unknown_stays": len(missing)},
        )


def _match_mimic_icd_ids(
    data_path: Path, stay_id_col: str, include: List[str], exclude: List[str],
    candidate_ids: Optional[Set[Any]] = None,
) -> Tuple[Set[Any], Set[Any]]:
    import pandas as pd

    stays_path = _find_table_file(data_path, ["icustays"])
    diag_path = _find_table_file(data_path, ["diagnoses_icd", "diagnoses"])
    if not stays_path or not diag_path:
        raise ExportCohortError(
            "icd_tables_missing", {"required_tables": ["icustays", "diagnoses_icd"]}
        )

    is_mimic3 = stay_id_col == "icustay_id"
    stays = _read_table_columns(
        stays_path, [stay_id_col, "stay_id", "icustay_id", "hadm_id"],
        mimic3_table="icustays" if is_mimic3 else None,
    )
    diag = _read_icd_columns(
        diag_path, ["hadm_id", "icd_code", "icd9_code", "diagnosis"],
        mimic3_table="diagnoses_icd" if is_mimic3 else None,
    )
    id_col = (
        stay_id_col
        if stay_id_col in stays.columns
        else ("stay_id" if "stay_id" in stays.columns else "icustay_id")
    )
    if (
        "hadm_id" not in stays.columns
        or "hadm_id" not in diag.columns
        or id_col not in stays.columns
    ):
        raise ExportCohortError("icd_join_columns_missing", {"database": "miiv"})

    code_col = next(
        (c for c in ["icd_code", "icd9_code", "diagnosis"] if c in diag.columns), None
    )
    if not code_col:
        raise ExportCohortError("icd_code_column_missing", {"database": "miiv"})

    joined = diag[["hadm_id", code_col]].merge(
        stays[["hadm_id", id_col]], on="hadm_id", how="inner"
    )
    codes = _normal_text_series(joined[code_col])
    known = codes.str.fullmatch(r"[A-Z0-9]+", na=False)
    _require_recorded_diagnosis(
        candidate_ids, set(joined.loc[known, id_col].dropna().tolist()), database="mimic",
    )

    def select(tokens: List[str]) -> Set[Any]:
        if not tokens:
            return set()
        mask = pd.Series(False, index=joined.index)
        for token in tokens:
            mask = mask | (known & codes.str.startswith(token))
        return set(joined.loc[mask, id_col].dropna().tolist())

    return select(include), select(exclude)


def _match_eicu_icd_ids(
    data_path: Path, include: List[str], exclude: List[str],
    candidate_ids: Optional[Set[Any]] = None,
) -> Tuple[Set[Any], Set[Any]]:
    import pandas as pd

    diag_path = _find_table_file(data_path, ["diagnosis"])
    if not diag_path:
        raise ExportCohortError(
            "icd_tables_missing", {"required_tables": ["diagnosis"]}
        )
    diag = _read_icd_columns(diag_path, ["patientunitstayid", "icd9code"])
    if "patientunitstayid" not in diag.columns:
        raise ExportCohortError("icd_join_columns_missing", {"database": "eicu"})
    if "icd9code" not in diag.columns:
        raise ExportCohortError("icd_code_column_missing", {"database": "eicu"})
    # eICU may store multiple ICD-9 and ICD-10 codes in one comma-separated
    # value. Match the beginning of each code, never arbitrary substrings of
    # another code or of diagnosisstring. The latter is descriptive text,
    # not an ICD code and does not establish a match or a coding version.
    codes = diag.assign(_code=diag["icd9code"].fillna("").astype(str).str.split(","))
    codes = codes.explode("_code", ignore_index=True)
    values = _normal_text_series(codes["_code"])
    known = values.str.fullmatch(r"[A-Z0-9]+", na=False)
    _require_recorded_diagnosis(
        candidate_ids, set(codes.loc[known, "patientunitstayid"].dropna().tolist()), database="eicu",
    )

    def select(tokens: List[str]) -> Set[Any]:
        if not tokens:
            return set()
        mask = pd.Series(False, index=codes.index)
        for token in tokens:
            mask = mask | (known & values.str.startswith(token))
        return set(codes.loc[mask, "patientunitstayid"].dropna().tolist())

    return select(include), select(exclude)


def _match_icd_ids(
    data_path: Path, database: str, id_col: str, include: List[str], exclude: List[str],
    candidate_ids: Optional[Set[Any]] = None,
) -> Tuple[Set[Any], Set[Any]]:
    db = _database_for_patient_filter(database)
    if db not in _ICD_SUPPORTED_DATABASES:
        raise ExportCohortError(
            "icd_filter_unsupported_database", {"database": database}
        )
    if db in {"miiv", "mimic", "miii"}:
        return _match_mimic_icd_ids(data_path, id_col, include, exclude, candidate_ids)
    return _match_eicu_icd_ids(data_path, include, exclude, candidate_ids)


def _cohort_id_column(frame: Any, preferred: str) -> Optional[str]:
    candidates = [
        preferred,
        "stay_id",
        "icustay_id",
        "patientunitstayid",
        "admissionid",
        "patientid",
        "CaseID",
    ]
    return next(
        (col for col in candidates if col in getattr(frame, "columns", [])), None
    )


def _truthy_mask(values: Any) -> Any:
    import pandas as pd

    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().any():
        return numeric.fillna(0) > 0
    lowered = values.fillna("").astype(str).str.strip().str.lower()
    return lowered.isin({"1", "true", "t", "yes", "y", "positive", "present"})


#: Row times a concept load returns, in hours after ICU admission: the merged
#: frame's ``charttime``, or the KDIGO bundle's own column on its special route.
_CONCEPT_ROW_TIME_COLUMNS = ("charttime", "datetime", "observationoffset")


def _concept_row_hours(frame: Any) -> Any:
    """Hours after ICU admission of each concept row, or None when untimed."""

    import pandas as pd

    column = next(
        (name for name in _CONCEPT_ROW_TIME_COLUMNS if name in frame.columns), None
    )
    if column is None:
        return None
    values = frame[column]
    if pd.api.types.is_timedelta64_dtype(values):
        return values / pd.Timedelta(hours=1)
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return values.astype(float)
    return None


def _positive_ids_from_concept_payload(
    payload: Any, id_col: str, spec: Dict[str, Any], window_end_hours: int
) -> Set[Any]:
    import pandas as pd

    frames = list(payload.values()) if isinstance(payload, dict) else [payload]
    matched: Set[Any] = set()
    for frame in frames:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            continue
        frame_id = _cohort_id_column(frame, id_col)
        if not frame_id:
            continue
        hours = _concept_row_hours(frame)
        if hours is None:
            # Without a row time the window cannot be applied, and a stay
            # positive only after it would enter the cohort.
            raise ExportCohortError(
                "concept_cohort_row_time_unavailable",
                {
                    "concepts": list(spec["concepts"]),
                    "time_columns": list(_CONCEPT_ROW_TIME_COLUMNS),
                },
            )

        mask = pd.Series(False, index=frame.index)
        for col in spec.get("positive", []):
            if col in frame.columns:
                mask = mask | _truthy_mask(frame[col])
        for col in spec.get("numeric_positive", []):
            if col in frame.columns:
                numeric = pd.to_numeric(frame[col], errors="coerce")
                mask = mask | (numeric.fillna(0) > 0)
        for col, (op, threshold) in (spec.get("thresholds") or {}).items():
            if col in frame.columns:
                numeric = pd.to_numeric(frame[col], errors="coerce")
                if op == "le":
                    mask = mask | ((numeric > 0) & (numeric <= threshold))
                elif op == "ge":
                    mask = mask | (numeric >= threshold)
        # ``primary_cohort.CONCEPT_POSITIVE_ROWS``: only a positive row charted
        # before the window's end admits a stay.  Row times are floored to the
        # hourly grid, so the row at the end hour was charted after it.
        mask = mask & hours.lt(window_end_hours)
        matched.update(frame.loc[mask, frame_id].dropna().tolist())
    return matched


def _match_concept_derived_cohort_ids(
    api: Any,
    data_path: str,
    database: str,
    id_col: str,
    base_ids: Set[Any],
    preset: str,
    window_hours: int,
    sepsis_load_kwargs: Optional[Dict[str, Any]] = None,
) -> Set[Any]:
    spec = _CONCEPT_DERIVED_COHORTS.get(preset)
    if not spec:
        return set(base_ids)
    # The window decides who enters; it is not a scoring window, so SOFA and
    # SOFA-2 inside a sepsis definition keep their own.
    load_kwargs: Dict[str, Any] = {}
    if _module_uses_sepsis_kwargs(spec["concepts"]):
        load_kwargs.update(sepsis_load_kwargs or {})
    try:
        payload = api.load_concepts(
            spec["concepts"],
            patient_ids={id_col: sorted(base_ids, key=lambda value: str(value))},
            database=database,
            data_path=str(data_path),
            merge=True,
            verbose=False,
            **load_kwargs,
        )
    except Exception as exc:
        raise ExportCohortError(
            "concept_cohort_unavailable",
            {"preset": preset, "concepts": spec["concepts"], "detail": str(exc)},
        ) from exc

    matched = _positive_ids_from_concept_payload(payload, id_col, spec, window_hours)
    if not matched and base_ids:
        return set()
    return set(base_ids) & matched


def _sample_export_cohort_ids(
    eligible_ids: Sequence[Any],
    max_patients: int,
    *,
    seed: int = _EXPORT_COHORT_SAMPLE_SEED,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Cap by a stable hash rank, returning IDs and aggregate sampling fields.

    The rank excludes the cap so increasing it keeps every previously sampled
    stay.  A heap holds only the chosen ranks; discovery supplies IDs only.
    Preserve the original order and metadata when the cap does not cut stays.
    """
    if max_patients <= 0 or len(eligible_ids) <= max_patients:
        return list(eligible_ids), {}

    sampled = heapq.nsmallest(
        max_patients,
        eligible_ids,
        key=lambda stay_id: (
            hashlib.sha256(f"{seed}:{stay_id}".encode("utf-8")).digest(),
            str(stay_id),
        ),
    )
    return sorted(sampled), {
        "sampling": {
            "method": "seeded_hash",
            "seed": seed,
            "eligible": len(eligible_ids),
            "selected": len(sampled),
        }
    }


#: How a receipt names a first-stay selection by the host recipe (S1663).
FIRST_STAY_WITHIN_DATABASE_RECORD_LABEL = {
    "en": "First ICU stay within this database's record (MIMIC has no outside or earlier stay history)",
    "zh": "数据库记录中的首次 ICU 入住（MIMIC 无院外/更早入住史）",
}


def _apply_first_stay_recipe(
    selected: Set[Any], *, data_path: str, database: str
) -> Tuple[Set[Any], Dict[str, Any]]:
    """Keep each patient's first ICU stay by the host's declared recipe.

    ``raw_source_authority`` owns the recipe and its proof over the source's
    whole official stay table; this only intersects the stays it flags with
    the demographic selection and records an aggregate receipt.
    """

    from easyicu.research_agent.acquisition.first_icu_stay import (
        COORDINATE_FLAG_COLUMN,
        COORDINATE_STAY_COLUMN,
        ORDER_RULE,
    )
    from easyicu.webserver import raw_source_authority

    try:
        derived, receipt = raw_source_authority.derive_raw_source_first_icu_stay(
            data_path=data_path, database=database
        )
    except raw_source_authority.RawSourceAuthorityError as exc:
        raise ExportCohortError(
            "export_first_icu_stay_unavailable",
            {"criterion": "first_icu_stay", "cause_code": str(exc.code)[:120]},
        ) from exc
    frame = derived.frame
    flagged = frame.loc[frame[COORDINATE_FLAG_COLUMN].eq(True), COORDINATE_STAY_COLUMN]
    first_stays = {int(value) for value in flagged.tolist()}
    before = len(selected)
    kept = {value for value in selected if _stay_key(value) in first_stays}
    return kept, {
        "rule": ORDER_RULE,
        "label": dict(FIRST_STAY_WITHIN_DATABASE_RECORD_LABEL),
        "scope": receipt.get("scope"),
        "identity_table": receipt.get("identity_table"),
        "identity_table_sha256": receipt.get("identity_table_sha256"),
        "order_column": receipt.get("order_column"),
        "selected_before": before,
        "selected": len(kept),
        "excluded": before - len(kept),
        "identifier_values_returned": False,
    }


def _stay_key(value: Any) -> Optional[int]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else None


def _resolve_export_cohort(
    data_path: str,
    database: str,
    cohort: Optional[Dict[str, Any]],
    max_patients: Optional[int],
    api: Any,
    progress: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    from easyicu.storage_seal_publication import assert_roots_published

    assert_roots_published([data_path])
    normalized = _normalize_export_cohort(cohort)
    sepsis_load_kwargs = _sepsis_runtime_kwargs(normalized.get("sepsis_definition"))
    max_n = _coerce_int(max_patients, 0, 0, None) if max_patients is not None else 0
    id_col = api.get_id_col_for_database(_database_for_patient_filter(database))
    patient_filter_db = _database_for_patient_filter(database)

    def emit(stage: str, **extra: Any) -> None:
        if progress is not None:
            progress(stage, extra)

    emit(
        "normalizing",
        preset=normalized["preset"],
        window_hours=normalized["observation_window_hours"],
    )

    filters_active = (
        normalized["preset"] != "all_icu"
        or normalized["age_min"] > 0
        or normalized["age_max"] < 100
        or normalized["min_icu_los_hours"] > 0
        or normalized["exclude_readmissions"]
        or normalized["icd_enabled"]
    )

    if not filters_active:
        emit("all_icu_ids", preset=normalized["preset"])
        listing: Dict[str, str] = {}
        ids_list, id_col = api.get_all_patient_ids(
            str(data_path),
            database=_database_for_patient_filter(database),
            max_patients=None,
            listing=listing,
        )
        uncapped = len(ids_list)
        ids_list, sampling = _sample_export_cohort_ids(ids_list, max_n)
        emit(
            "all_icu_selected", selected=len(ids_list), max_patients_applied=bool(max_n),
            **sampling,
        )
        return {
            "patient_ids": {id_col: list(ids_list)} if ids_list else None,
            "cohort_size": len(ids_list),
            "id_col": id_col,
            "cohort_contract": normalized,
            "cohort_report": {
                "mode": "all_icu",
                "count_unit": "icu_stay",
                "selected": len(ids_list),
                "max_patients_applied": bool(max_n),
                **sampling,
                "applied_filters": [],
                # Which stay-table file the universe was read from; csv_fallback
                # only when the Parquet stay table is absent (delta17c).
                **(
                    {"source_format": listing["source_format"]}
                    if listing.get("source_format") else {}
                ),
                # Discovery now counts the eligible stays before sampling.
                # Keep the historical report unchanged for nonbinding caps,
                # including the case where the cap equals the source count.
                **(
                    {
                        "source_total": uncapped,
                        "selected_before_cap": uncapped,
                    }
                    if not max_n or len(ids_list) < max_n or sampling
                    else {}
                ),
                **(
                    {
                        "cap": {
                            "max_patients": max_n,
                            "rule": (
                                "seeded_random_sample" if sampling
                                else listing.get("order") or "unrecorded"
                            ),
                            "cut": (
                                True if sampling
                                else None if len(ids_list) >= max_n else False
                            ),
                        }
                    }
                    if max_n
                    else {}
                ),
            },
            "sepsis_load_kwargs": sepsis_load_kwargs,
        }

    from easyicu.patient_filter import PatientFilter

    emit(
        "demographics_filter",
        preset=normalized["preset"],
        age_min=normalized["age_min"],
        age_max=normalized["age_max"],
        min_icu_los_hours=normalized["min_icu_los_hours"],
        exclude_readmissions=normalized["exclude_readmissions"],
    )
    from easyicu.webserver import raw_source_authority

    first_stay_requested = bool(
        normalized["exclude_readmissions"] or normalized["preset"] == "adult_first"
    )
    # MIMIC exposes no absolute patient ICU ordinal to PatientFilter; the host's
    # declared recipe (the same one planning and the run apply) selects each
    # patient's first ICU stay within this database's record instead.
    first_stay_by_recipe = first_stay_requested and (
        raw_source_authority.extraction_applies_first_stay_recipe(database)
    )
    pf = PatientFilter(database=patient_filter_db, data_path=data_path, verbose=False)
    filtered = pf.filter(
        age_min=normalized["age_min"] if normalized["age_min"] > 0 else None,
        age_max=normalized["age_max"] if normalized["age_max"] < 100 else None,
        first_icu_stay=(
            True if first_stay_requested and not first_stay_by_recipe else None
        ),
        los_min=(
            normalized["min_icu_los_hours"]
            if normalized["min_icu_los_hours"] > 0
            else None
        ),
        los_max=None,
        has_sepsis=None,
        return_dataframe=True,
    )
    source_total = _positive_int(getattr(pf, "_last_original_count", None))
    # Each demographic criterion with the stays it excluded.  A filter that
    # does not count them leaves the report as before: its criteria then stand
    # as one step.
    counted_steps = getattr(pf, "last_selection_steps", None)
    demographic_steps = (
        [dict(step) for step in counted_steps()] if callable(counted_steps) else None
    )
    if "patient_id" not in filtered.columns:
        raise ExportCohortError(
            "cohort_filter_missing_patient_id", {"database": database}
        )
    selected: Set[Any] = set(filtered["patient_id"].dropna().tolist())
    applied = ["demographics"]
    first_stay_report: Optional[Dict[str, Any]] = None
    if first_stay_by_recipe:
        selected, first_stay_report = _apply_first_stay_recipe(
            selected, data_path=data_path, database=database
        )
        applied.append("first_icu_stay")
    before_concept = len(selected)
    concept_matches: Optional[int] = None
    before_icd = len(selected)
    emit("demographics_selected", selected=before_concept)

    if normalized["preset"] in _CONCEPT_DERIVED_COHORTS:
        spec = _CONCEPT_DERIVED_COHORTS[normalized["preset"]]
        emit(
            "concept_prefilter",
            preset=normalized["preset"],
            concepts=spec["concepts"],
            candidates=before_concept,
            window_hours=normalized["observation_window_hours"],
        )
        selected = _match_concept_derived_cohort_ids(
            api,
            str(data_path),
            database,
            id_col,
            selected,
            normalized["preset"],
            normalized["observation_window_hours"],
            sepsis_load_kwargs,
        )
        concept_matches = len(selected)
        before_icd = len(selected)
        applied.append("concept_prefilter")
        emit(
            "concept_prefilter_selected",
            preset=normalized["preset"],
            selected=concept_matches,
        )

    include_ids: Set[Any] = set()
    exclude_ids: Set[Any] = set()
    if normalized["icd_enabled"]:
        emit(
            "icd_filter",
            include_tokens=len(normalized["icd_include"]),
            exclude_tokens=len(normalized["icd_exclude"]),
        )
        include_ids, exclude_ids = _match_icd_ids(
            Path(data_path).expanduser(),
            database,
            id_col,
            normalized["icd_include"],
            normalized["icd_exclude"],
            selected,
        )
        if normalized["icd_include"]:
            selected = selected & include_ids
        if normalized["icd_exclude"]:
            selected = selected - exclude_ids
        applied.append("icd")
        emit(
            "icd_selected",
            selected=len(selected),
            include_matches=len(include_ids),
            exclude_matches=len(exclude_ids),
        )

    ids = sorted(selected, key=lambda value: str(value))
    uncapped = len(ids)
    ids, sampling = _sample_export_cohort_ids(ids, max_n)
    emit(
        "cohort_selected",
        selected=len(ids),
        selected_before_cap=uncapped,
        max_patients_applied=bool(max_n and uncapped > max_n),
        **sampling,
    )

    return {
        "patient_ids": {id_col: ids} if ids else {id_col: []},
        "cohort_size": len(ids),
        "id_col": id_col,
        "cohort_contract": normalized,
        "cohort_report": {
            "mode": normalized["preset"],
            "count_unit": "icu_stay",
            "source_total": source_total,
            "selected": len(ids),
            "selected_before_cap": uncapped,
            "selected_before_concept_prefilter": before_concept,
            **(
                {"demographic_steps": demographic_steps}
                if demographic_steps is not None
                else {}
            ),
            "concept_matches": concept_matches,
            "selected_before_icd": before_icd,
            "max_patients_applied": bool(max_n and uncapped > max_n),
            **sampling,
            **(
                {
                    "cap": {
                        "max_patients": max_n,
                        "rule": (
                            "seeded_random_sample" if sampling else "identifier_text_order"
                        ),
                        "cut": uncapped > max_n,
                    }
                }
                if max_n
                else {}
            ),
            "applied_filters": applied,
            **({"first_icu_stay": first_stay_report} if first_stay_report else {}),
            "icd": {
                "enabled": normalized["icd_enabled"],
                "include_tokens": normalized["icd_include"],
                "exclude_tokens": normalized["icd_exclude"],
                "include_matches": len(include_ids),
                "exclude_matches": len(exclude_ids),
            },
        },
        "sepsis_load_kwargs": sepsis_load_kwargs,
    }


@_refuse_damaged_members
def preview_export_cohort(
    data_path: str,
    database: str,
    cohort: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve an extraction cohort and return aggregate, path-free metadata.

    The extraction owner remains the single authority for cohort semantics.
    This adapter intentionally discards the resolved identifier vector, id
    column, loader kwargs, and host path before returning to Copilot.
    """

    import easyicu.api as api

    resolved = _resolve_export_cohort(
        str(data_path),
        database,
        cohort,
        None,
        api,
    )
    return {
        "schema_version": "easyicu_export_cohort_preview_v1",
        "database": normalize_database_key(database),
        "cohort_size": int(resolved.get("cohort_size") or 0),
        "cohort_contract": dict(resolved.get("cohort_contract") or {}),
        "cohort_report": dict(resolved.get("cohort_report") or {}),
        "privacy": {
            "patient_ids_returned": False,
            "raw_rows_returned": False,
            "host_path_returned": False,
        },
    }


def normalize_export_cohort_contract(
    cohort: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compile one public, path-free Data Extraction cohort contract."""

    return _normalize_export_cohort(dict(cohort) if isinstance(cohort, Mapping) else None)


#: What an export's cohort and scores mean, recorded in its manifest.  Version 3
#: admits a concept-derived cohort only on a positive row charted before the end
#: of its window (``primary_cohort.CONCEPT_POSITIVE_ROWS``), and never uses that
#: window as a scoring window.  Version 2 also admitted a stay on a row at the
#: window's end hour, which was charted in the hour after the window.  Version 1
#: exports carry no record: they admitted a stay on a positive row at any time,
#: and scored SOFA and SOFA-2 over the observation window instead of their own.
EXPORT_COHORT_EXECUTION_SCHEMA = "easyicu.export-cohort-execution/3"
_EXPORT_COHORT_EXECUTION_V2 = "easyicu.export-cohort-execution/2"
#: The SOFA and SOFA-2 callbacks' own worst-value window.
_SCORE_WINDOW_HOURS = 24


def export_cohort_execution(cohort: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The executed cohort and score rule an export manifest records."""

    normalized = normalize_export_cohort_contract(cohort)
    window = None
    if normalized["preset"] in _CONCEPT_DERIVED_COHORTS:
        window = {
            "definition": normalized["preset"],
            "positive_rows": primary_cohort.CONCEPT_POSITIVE_ROWS,
            "window_end_hours": int(normalized["observation_window_hours"]),
        }
    return {
        "schema_version": EXPORT_COHORT_EXECUTION_SCHEMA,
        "concept_cohort_window": window,
        "score_window_hours": _SCORE_WINDOW_HOURS,
    }


def _recorded_adult_floor_holds(contract: Any) -> bool:
    """Whether a recorded adult preset executed with the adult age floor."""

    if not isinstance(contract, Mapping):
        return True
    preset = str(contract.get("preset") or "").strip().lower()
    if preset not in primary_cohort.ADULT_COHORT_PRESETS:
        return True
    try:
        recorded = int(float(contract.get("age_min")))
    except (TypeError, ValueError):
        return False
    return recorded >= primary_cohort.ADULT_AGE_FLOOR_YEARS


def export_cohort_execution_current(manifest: Mapping[str, Any]) -> bool:
    """Whether an export's cohort and scores mean what this owner executes now.

    A manifest without a record predates version 2.  Its rows still agree when
    neither change could have reached them: no concept-derived cohort, and an
    observation window equal to the scores' own window.  A version 2 record
    differs only in which concept rows admitted a stay, so its rows agree when
    it records no concept-derived cohort.

    The manifest records the contract as it executed.  An adult preset
    recorded with a minimum age below the adult floor was extracted before
    the floor was part of the preset, so its rows may include children.
    """

    if not _recorded_adult_floor_holds(manifest.get("cohort_contract")):
        return False
    record = manifest.get("cohort_execution")
    if isinstance(record, Mapping):
        version = record.get("schema_version")
        if version == _EXPORT_COHORT_EXECUTION_V2:
            return record.get("concept_cohort_window") is None
        return version == EXPORT_COHORT_EXECUTION_SCHEMA
    contract = manifest.get("cohort_contract")
    normalized = normalize_export_cohort_contract(
        contract if isinstance(contract, Mapping) else None
    )
    return (
        normalized["preset"] not in _CONCEPT_DERIVED_COHORTS
        and int(normalized["observation_window_hours"]) == _SCORE_WINDOW_HOURS
    )


#: Contract fields that decide which stays an export holds.
_EXPORT_POPULATION_FIELDS = (
    "preset",
    "age_min",
    "age_max",
    "min_icu_los_hours",
    "exclude_readmissions",
    "icd_enabled",
    "icd_include",
    "icd_exclude",
)


def export_rows_decided_by(cohort: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The parts of a cohort contract that decide an export's rows now.

    The population fields decide which stays enter.  The observation window
    decides membership only for a concept-derived cohort; it bounds neither
    the other rows nor the scores (``cohort_execution``).  A sepsis definition
    executes through its runtime arguments, and its profile labels select no
    rows.  Two contracts with the same answer extract the same rows.
    """

    normalized = normalize_export_cohort_contract(
        dict(cohort) if isinstance(cohort, Mapping) else None
    )
    rows: Dict[str, Any] = {
        field: normalized[field] for field in _EXPORT_POPULATION_FIELDS
    }
    if normalized["preset"] in _CONCEPT_DERIVED_COHORTS:
        rows["observation_window_hours"] = int(normalized["observation_window_hours"])
    rows["sepsis_runtime_kwargs"] = dict(
        normalized["sepsis_definition"]["runtime_kwargs"]
    )
    return rows


def resolve_registered_export_binding(
    export_path: str,
    database: str,
) -> Dict[str, Any]:
    """Resolve a registered module export to its sealed raw-source binding.

    The returned paths are host-internal inputs for other WebApp owner modules
    and must never be projected to the browser or model.
    """

    try:
        requested_database = normalize_database_key(database)
    except KeyError as exc:
        raise ExportCohortError(
            "registered_export_database_unknown",
            {"database": str(database or "")[:40]},
        ) from exc
    try:
        registered_path = Path(export_path).expanduser().resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ExportCohortError("registered_export_path_unavailable") from exc
    if not registered_path.is_dir():
        raise ExportCohortError("registered_export_path_unavailable")

    manifest = _read_export_manifest(registered_path)
    if not manifest:
        raise ExportCohortError("registered_export_manifest_required")
    try:
        manifest_database = normalize_database_key(manifest.get("database"))
    except KeyError as exc:
        raise ExportCohortError("registered_export_manifest_database_unknown") from exc
    if manifest_database != requested_database:
        raise ExportCohortError(
            "registered_export_database_mismatch",
            {
                "requested_database": requested_database,
                "manifest_database": manifest_database,
            },
        )

    raw_source = str(manifest.get("data_path") or "").strip()
    source_authority_receipt: Optional[Dict[str, Any]] = None
    if raw_source:
        try:
            raw_path = Path(raw_source).expanduser().resolve(strict=True)
        except (FileNotFoundError, OSError) as exc:
            raise ExportCohortError("registered_export_source_path_unavailable") from exc
        if not raw_path.is_dir():
            raise ExportCohortError("registered_export_source_path_unavailable")
    else:
        # Legacy module exports predate the sealed ``data_path`` coordinate.
        # They may be migrated only through the host-only, digest-bound source
        # authority; never infer a raw directory from a sibling, label, or
        # database name.  Import locally so the generic Data Extraction owner
        # remains independent of an optional Web-host migration capability.
        from easyicu.webserver import raw_source_authority

        try:
            raw_source_binding = (
                raw_source_authority.resolve_raw_mimic_iv_source_binding(
                    export_path=registered_path,
                    database=requested_database,
                )
            )
        except raw_source_authority.RawSourceAuthorityError as exc:
            raise ExportCohortError(
                "registered_export_raw_source_authority_invalid",
                {"authority_error": exc.code},
            ) from exc
        if raw_source_binding is None:
            raise ExportCohortError("registered_export_source_path_required")
        raw_path = raw_source_binding.source_root
        source_authority_receipt = raw_source_binding.public_receipt()
    return {
        "database": requested_database,
        "export_path": str(registered_path),
        "source_data_path": str(raw_path),
        "manifest": manifest,
        "source_authority_receipt": source_authority_receipt,
    }


@_refuse_damaged_members
def preview_registered_export_icd_cohort(
    export_path: str,
    database: str,
    cohort: Optional[Mapping[str, Any]],
    *,
    include_codes: Sequence[str],
    exclude_codes: Sequence[str],
) -> Dict[str, Any]:
    """Preview an ICD cohort from a registered EasyICU export.

    Registered sources point at the module export used by the review surfaces,
    while cohort filtering is owned by the raw-table extraction path recorded
    in that export's manifest. Resolve that binding host-side and return only
    the aggregate, path-free preview contract.
    """

    try:
        binding = resolve_registered_export_binding(export_path, database)
    except ExportCohortError as exc:
        code_map = {
            "registered_export_database_unknown": "icd_preview_database_unknown",
            "registered_export_path_unavailable": "icd_preview_export_path_unavailable",
            "registered_export_manifest_required": "icd_preview_export_manifest_required",
            "registered_export_manifest_database_unknown": "icd_preview_manifest_database_unknown",
            "registered_export_database_mismatch": "icd_preview_database_mismatch",
            "registered_export_source_path_required": "icd_preview_source_path_required",
            "registered_export_source_path_unavailable": "icd_preview_source_path_unavailable",
            "registered_export_raw_source_authority_invalid": "icd_preview_source_authority_invalid",
        }
        raise ExportCohortError(
            code_map.get(exc.error, exc.error),
            {
                key: value
                for key, value in exc.detail.items()
                if key != "error"
            },
        ) from exc
    manifest = binding["manifest"]
    requested_database = str(binding["database"])
    raw_path = str(binding["source_data_path"])

    manifest_cohort = manifest.get("cohort_contract")
    base_cohort = (
        dict(cohort)
        if isinstance(cohort, Mapping) and cohort
        else (
            dict(manifest_cohort)
            if isinstance(manifest_cohort, Mapping)
            else {}
        )
    )
    base_cohort.update(
        {
            "icd_enabled": True,
            "icd_include": list(include_codes),
            "icd_exclude": list(exclude_codes),
        }
    )
    try:
        return preview_export_cohort(
            raw_path, requested_database, base_cohort
        )
    except ExportCohortError:
        raise
    except (FileNotFoundError, OSError) as exc:
        raise ExportCohortError("icd_preview_source_tables_unavailable") from exc
    except Exception as exc:
        from easyicu.patient_filter import PatientFilterCriterionError

        if isinstance(exc, PatientFilterCriterionError):
            raise ExportCohortError(
                str(exc.code or "patient_filter_criterion_unavailable"),
                {"criterion": str(exc.criterion or "")[:80]},
            ) from exc
        raise


def _module_uses_sepsis_kwargs(concepts: List[str]) -> bool:
    sepsis_concepts = {"susp_inf", "sep3", "sep3_sofa2"}
    return any(str(concept) in sepsis_concepts for concept in concepts)


def _materialize_concept_load_plan(frame: Any, plan: ConceptLoadPlan) -> Any:
    """Project loader source columns back onto the requested public outputs."""

    if not plan.materializations or frame is None or not hasattr(frame, "columns"):
        return frame

    projected = frame
    copied = False
    for binding in plan.materializations:
        output = binding.output_concept
        source = binding.source_concept
        if output in projected.columns or source not in projected.columns:
            continue
        if not copied:
            projected = projected.copy()
            copied = True
        projected[output] = projected[source]

    removable_sources = {
        binding.source_concept
        for binding in plan.materializations
        if binding.source_concept not in plan.output_concepts
        and binding.output_concept in projected.columns
        and binding.source_concept in projected.columns
    }
    if removable_sources:
        if not copied:
            projected = projected.copy()
        projected = projected.drop(columns=sorted(removable_sources))
    return projected


def _prepare_export_availability(
    frame: Any,
    *,
    module: str,
    plan: ConceptLoadPlan,
    records: Mapping[str, ConceptAvailabilityRecord],
    dictionary: Any,
) -> tuple[Any, Dict[str, Any]]:
    """Materialize only owner-explained gaps; retain missing-binding failures."""
    from easyicu.api.extraction import _native_export_empty_schema_frame

    template = _native_export_empty_schema_frame(
        module=module, requested_concepts=list(plan.output_concepts), dictionary=dictionary,
    )
    source_by_output = {
        binding.output_concept: binding.source_concept for binding in plan.materializations
    }
    statuses: Dict[str, Any] = {}
    for concept in plan.output_concepts:
        record = records.get(source_by_output.get(concept, concept))
        if concept not in frame.columns:
            if record is None or record.reason == "mapped_present":
                continue
            frame[concept] = template[concept].reindex(frame.index)
        non_null = int(frame[concept].notna().sum())
        unavailable = record is not None and record.status == "blocked" and non_null == 0
        status = {
            "availability": (
                "structurally_unavailable_placeholder" if unavailable
                else "produced_all_null" if non_null == 0 else "available"
            ),
            "non_null": non_null,
        }
        if record is not None and non_null == 0:
            status["reason_code"] = record.reason_code or record.reason
            if record.evaluation_status is not None:
                status["evaluation_status"] = record.evaluation_status
            if record.missing_tables:
                status["missing_tables"] = list(record.missing_tables)
        statuses[concept] = status
    if frame.empty:
        # Even a whole zero-row module needs physical identity/time keys.
        coordinates = ["charttime"]
        if entity_id_contract.resolve_entity_id_column(frame.columns) is None:
            coordinates.append("stay_id")
        for coordinate in coordinates:
            if coordinate in template and coordinate not in frame:
                frame[coordinate] = template[coordinate]
    return frame, statuses


def _export_time_resolution(
    module: str, frame: Any, concepts: Sequence[str], *, identity_column: str,
) -> dict:
    if module not in SUBHOUR_MODULE_INTERVALS:
        return {}
    return {
        "time_resolution": {
            "interval_minutes": SUBHOUR_MODULE_INTERVALS[module].total_seconds() / 60,
            "signals": resolution_summary(frame, id_column=identity_column, concepts=concepts),
        },
    }


def _write_export_module_attempt(
    batch_size, out, *, mod, load_plan, module_concepts, load_kwargs,
    cohort_contract, sepsis_load_kwargs, stay_time_upper_bounds, export_format,
    provenance_capture, database_class_prefixes, unmapped_schemas, staged=False,
):
    import easyicu.api as api
    from easyicu.api import extraction
    from easyicu.resources import load_dictionary
    from easyicu.source_bounds import bounds_scope

    database = load_kwargs["database"]
    metadata_database = str(database).strip().lower()
    metadata_dictionary = load_dictionary(include_sofa2=True, source_name=metadata_database)
    # The runner resolved the source configuration once; reuse its class prefixes.
    metadata_class_prefixes = tuple(database_class_prefixes)
    ext = _EXPORT_EXT.get(export_format, "csv")
    module_availability: Dict[str, ConceptAvailabilityRecord] = {}
    metadata_file_bindings = []
    runtime_unavailable = []
    with observe_extraction_cache(unmapped_schemas) as cache, bounds_scope() as module_source_records:
        df = extraction._load_module_concepts(
            api.load_concepts,
            module_name=mod,
            load_kwargs={
                **load_kwargs,
                "batch_size": batch_size,
                "availability_sink": module_availability,
                "_provenance_sink": provenance_capture.recorder(
                    concepts=list(load_plan.source_concepts),
                    cohort_contract=cohort_contract,
                    resolver_parameters=sepsis_load_kwargs,
                ),
            },
        )
    if isinstance(df, dict):
        df = {
            key: _materialize_concept_load_plan(sub, load_plan)
            for key, sub in df.items()
        }
    else:
        df = _materialize_concept_load_plan(df, load_plan)
        if mod == "sofa2_score" and "sofa2" in df:
            # Use native publication's R8 total while preserving
            # the web frame's existing receipt columns and dtypes.
            rebuilt = extraction._recompute_native_sofa2_aggregate_frame(
                df.copy(deep=False), module=mod,
                requested_concepts=module_concepts, database=database,
            )
            df["sofa2"] = rebuilt["sofa2"].astype(df["sofa2"].dtype)
            del rebuilt
    written: List[Dict[str, Any]] = []
    frames = ((f"{mod}__{key}.{ext}", frame) for key, frame in df.items()) if isinstance(
        df, dict
    ) else ((f"{mod}.{ext}", df),)
    for fname, frame in frames:
        if mod not in {"demographics", "outcome"}:
            frame, _ = extraction._enforce_native_export_time_axis(
                frame, module=mod, database=database,
                stay_time_upper_bounds=stay_time_upper_bounds,
            )
        frame, statuses = _prepare_export_availability(
            frame, module=mod, plan=load_plan,
            records=module_availability, dictionary=metadata_dictionary,
        )
        binding = _build_export_file_metadata_binding(
            relative_path=fname,
            module=mod,
            frame=frame,
            concept_ids=module_concepts,
            database=metadata_database,
            database_class_prefixes=metadata_class_prefixes,
            dictionary=metadata_dictionary,
        )
        rows = _write_frame(frame, out / fname, export_format)
        written.append(
            {
                "file": fname,
                "module": mod,
                "concepts": len(module_concepts),
                "concept_ids": list(module_concepts),
                "rows": rows,
                **({} if staged else _export_time_resolution(
                    mod, frame, module_concepts, identity_column=binding.identity_column,
                )),
                **member_digest_record(out / fname),
                "column_metadata_columns": list(binding.columns),
                "concept_status": statuses,
            }
        )
        metadata_file_bindings.append(binding)
    for concept in module_concepts:
        unavailable_status = next((
            entry["concept_status"][concept]
            for entry in written
            if entry["concept_status"].get(concept, {}).get("availability")
            == "structurally_unavailable_placeholder"
        ), None)
        if unavailable_status is not None:
            runtime_unavailable.append({
                "concept_id": concept, "module": mod, "database": database,
                "status": "structurally_unavailable",
                "reason_code": unavailable_status["reason_code"],
            })
    return (
        written, [binding.to_dict() for binding in metadata_file_bindings], runtime_unavailable,
        module_source_records, provenance_capture.finish()["snapshots"],
        cache.unmapped_schemas(),
        {"executed_batches": cache.batches or 1, "keep_cache_by_source_table": cache.tables},
    )


def _web_stay_bounds(load, *, mod, database, data_path, patient_ids, batch_size):
    from easyicu.api import extraction

    try:
        return extraction._native_export_stay_time_upper_bounds(load(
            ["los_icu"], database=database, data_path=data_path, patient_ids=patient_ids,
            batch_size=batch_size, verbose=False, merge=True,
        ))
    except ConceptExtractionUnavailable as exc:
        raise ExportCohortError("stay_time_upper_bounds_unavailable", {
            "module": mod, "stage": exc.stage, "reason": exc.detail,
        }) from exc


def _write_web_partition(size, directory, *, operation, id_col, ids, binding, cohort_size, keep_cache):
    from easyicu.api import keep_cache as retain_cache, load_concepts
    from easyicu.storage_binding import binding_unit

    kwargs = operation.keywords
    ids = ids[:size]
    load = {**kwargs["load_kwargs"], "patient_ids": {id_col: ids}, "concept_workers": 1}
    staged = len(ids) < cohort_size
    bounds = {}
    cache = retain_cache(database=load["database"], data_path=load["data_path"],
                         use_sofa2=load["use_sofa2"]) if keep_cache else nullcontext()
    with binding_unit(binding), cache:
        if kwargs["mod"] not in {"demographics", "outcome"}:
            bounds = _web_stay_bounds(load_concepts, mod=kwargs["mod"], database=load["database"],
                                      data_path=load["data_path"], patient_ids=load["patient_ids"], batch_size=len(ids))
        result = operation(len(ids), directory, load_kwargs=load, stay_time_upper_bounds=bounds,
                           export_format="parquet" if staged else kwargs["export_format"], staged=staged)
    return (*result, len(bounds))


def _assemble_web_partitions(parts, staging, out, kwargs):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from easyicu.api import extraction
    from easyicu.resources import load_dictionary

    written, bindings, entries = [], [], {}
    for index, (files, *_) in enumerate(parts):
        for entry in files:
            entries.setdefault(entry["file"], []).append((staging / str(index) / entry["file"], entry))
    export_format, mod = kwargs["export_format"], kwargs["mod"]
    database = kwargs["load_kwargs"]["database"].strip().lower()
    dictionary = load_dictionary(include_sofa2=True, source_name=database)
    for name, shards in entries.items():
        schema = pa.unify_schemas([pq.read_schema(path) for path, _ in shards], promote_options="permissive")
        dest = out / Path(name).with_suffix("." + _EXPORT_EXT.get(export_format, "csv"))
        merged = dest if export_format == "parquet" else staging / name
        rows, statuses = sum(entry["rows"] for _, entry in shards), {}
        with pq.ParquetWriter(merged, schema, compression="snappy") as writer:
            for path, entry in shards:
                extraction._append_isolated_stream_batch(
                    path, writer=writer, schema=schema, pyarrow_module=pa, parquet_module=pq,
                )
                for concept, status in entry["concept_status"].items():
                    previous = statuses.get(concept, status)
                    count = statuses.get(concept, {}).get("non_null", 0) + status["non_null"]
                    empty = previous if previous["availability"] == "produced_all_null" else status
                    statuses[concept] = {"availability": "available", "non_null": count} if count else empty
        if export_format != "parquet":
            _write_web_partition_format(pq.ParquetFile(merged), dest, export_format)
        binding = _build_export_file_metadata_binding(
            relative_path=dest.name, module=mod, frame=schema.empty_table().to_pandas(),
            concept_ids=kwargs["module_concepts"], database=database,
            database_class_prefixes=kwargs["database_class_prefixes"], dictionary=dictionary,
        )
        bindings.append(binding.to_dict())
        written.append({**shards[0][1], "file": dest.name, "rows": rows, "concept_status": statuses,
                        "column_metadata_columns": list(binding.columns), **member_digest_record(dest),
                        **_export_time_resolution(mod, merged, kwargs["module_concepts"],
                                                  identity_column=binding.identity_column)})
    unavailable = {record["concept_id"]: record for part in parts for record in part[2] if any(
        entry["concept_status"].get(record["concept_id"], {}).get("availability")
        == "structurally_unavailable_placeholder" for entry in written
    )}
    snapshots = {snapshot["snapshot_sha256"]: snapshot for part in parts for snapshot in part[4]}
    return written, bindings, list(unavailable.values()), (row for part in parts for row in part[3]), list(snapshots.values())


def _write_web_partition_format(parquet, dest, export_format):
    columns = parquet.schema_arrow.names
    batches = parquet.iter_batches(batch_size=64 * 1024)
    if export_format == "excel":
        from openpyxl import Workbook

        if parquet.metadata.num_rows >= 1_048_576:
            raise ValueError("Excel export exceeds the worksheet row limit")
        book = Workbook(write_only=True)
        sheet = book.create_sheet("Sheet1")
        sheet.append(columns)
        for batch in batches:
            for row in batch.to_pylist():
                sheet.append([row[column] for column in columns])
        book.save(dest)
    else:
        with dest.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerow(columns)
            for batch in batches:
                batch.to_pandas().to_csv(handle, index=False, header=False)


def _run_guarded_web_module(operation, out, *, patient_ids, size, budget, binding, job, progress, keep_cache):
    from shutil import move
    from tempfile import TemporaryDirectory
    from easyicu.api import extraction
    from easyicu.runtime.memory_manager import ExtractionCacheStats

    kwargs = operation.keywords
    database, path = (kwargs["load_kwargs"][key] for key in ("database", "data_path"))
    (id_col, ids), = patient_ids.items()
    ordered, planned, _ = extraction._order_stream_patient_ids(ids, size, database)
    cache = ExtractionCacheStats(kwargs["unmapped_schemas"])
    parts, receipts, offset = [], [], 0
    with TemporaryDirectory(prefix=".easyicu-web-", dir=out) as work:
        staging = Path(work)
        while offset < len(ordered):
            target = staging / str(len(parts))
            target.mkdir()

            def publish(directory, result):
                for entry in result[0]:
                    move(directory / entry["file"], target / entry["file"])

            partition_operation = partial(operation, unmapped_schemas=cache.unmapped_schemas())
            result, receipt = extraction.run_guarded_extraction(
                partial(_write_web_partition, operation=partition_operation, id_col=id_col,
                        ids=ordered[offset:offset + size], binding=binding, cohort_size=len(ordered), keep_cache=keep_cache),
                database=database, module=kwargs["mod"], cohort_size=len(ordered), batch_size=size,
                budget=budget, data_path=path, publish=publish,
                cancelled=lambda: getattr(job, "cancel_requested", False),
            )
            written, bindings, unavailable, source_records, snapshots, unmapped, execution, bounded = result
            cache.absorb_batch({"tables": execution["keep_cache_by_source_table"], "unmapped": unmapped})
            parts.append((written, bindings, unavailable, source_records, snapshots, bounded))
            receipts.append(receipt)
            size = receipt["final_batch_size"]
            offset += size
            if planned > 1 or receipt["downgrades"]:
                job.emit({**progress, "type": "progress", "phase": "batch", "batch_index": len(parts)})
        if len(parts) == 1:
            for entry in parts[0][0]:
                move(staging / "0" / entry["file"], out / entry["file"])
            result = parts[0][:5]
        else:
            result = _assemble_web_partitions(parts, staging, out, kwargs)
    execution = {
        "planned_batches": planned, "executed_batches": len(parts),
        "keep_cache_by_source_table": cache.tables,
    }
    return (*result, cache.unmapped_schemas(), execution), sum(part[5] for part in parts), {
        **max(receipts, key=lambda receipt: receipt.get("process_tree_peak_rss_mb", 0)),
        "final_batch_size": size, "downgrades": [event for receipt in receipts for event in receipt["downgrades"]],
        "planned_partition_count": planned, "executed_partition_count": len(parts),
        "batch_process_isolation": True,
    }


def make_export_runner(
    data_path: str,
    database: str,
    modules: Optional[List[str]] = None,
    concepts: Any = None,
    export_format: str = "csv",
    merge: bool = False,
    out_dir: Optional[str] = None,
    create_run_subdir: bool = False,
    max_patients: Optional[int] = None,
    cohort: Optional[Dict[str, Any]] = None,
    include_feature_definitions: bool = True,
    memory_budget: Optional[ExtractionMemoryBudget] = None,
) -> Any:
    """Build a job runner that extracts the selected feature modules to disk.

    Loads and writes each module in a guarded worker. Each module is
    written as ``{module}.{ext}`` plus a
    ``_manifest.json``. ``max_patients`` caps the cohort (None = all). Emits one
    ``progress`` event per module.
    """
    from easyicu.webserver.hosted import is_hosted, require_path

    minute_modules = minute_export_modules(database, modules, concepts)
    require_path(data_path)
    if is_hosted():
        _resolve_export_out_dir(
            out_dir=out_dir, database=database, export_format=export_format, create_run_subdir=False,
        )

    def runner(job: Any) -> Dict[str, Any]:
        import json
        import time

        require_path(data_path)
        from easyicu.synthetic_sources import verify_source
        synthetic_input_proof = verify_source(data_path)
        if is_hosted():
            _resolve_export_out_dir(
                out_dir=out_dir, database=database, export_format=export_format, create_run_subdir=False,
            )
        quality = _conversion_quality_for_path(Path(data_path).expanduser())
        if quality["data_quality_status"] != "clean":
            raise ExportCohortError("source_conversion_quality_incomplete", quality)

        import easyicu.api as api
        from easyicu.api import extraction
        from easyicu.source_bounds import bounds_totals
        from easyicu.api.concepts import load_concepts as standard_load_concepts
        from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
        from easyicu.concept.metadata_sidecar import (
            EXPORT_PHYSICAL_SCOPE,
            ColumnMetadataFileBinding,
            ColumnMetadataSidecar,
            write_content_addressed_sidecar,
        )
        from easyicu.config import load_src_cfg
        from easyicu.resources import load_dictionary
        from easyicu.concept.provenance_capture import ExtractionProvenanceCapture

        provenance_capture = ExtractionProvenanceCapture()
        provenance_snapshots = []
        budget = memory_budget or resolve_extraction_memory_budget()
        guarded = api.load_concepts is standard_load_concepts and _write_frame is _standard_write_frame
        # Production web resolves a fixed execution budget just like the API's explicit argument.
        execution_budget = replace(budget, source="explicit_argument") if guarded else budget
        planning_mb = execution_budget.planning_available_mb
        rss_guard = {}

        # Internal SIC case fields are opt-in and excluded from the ordinary
        # default catalog; explicit authorized callers may select this module.
        if modules and "sic_case_landmark" in modules:
            if str(database).strip().lower() != "sic":
                raise ValueError("SIC case landmark module requires SICdb")
            CONCEPT_GROUPS_INTERNAL = {
                **CONCEPT_GROUPS_INTERNAL,
                "sic_case_landmark": extraction.EXTRACT_MODULES["sic_case_landmark"],
            }
        if minute_modules:
            CONCEPT_GROUPS_INTERNAL = {**CONCEPT_GROUPS_INTERNAL, **minute_modules}
        sel_modules = [
            m
            for m in (modules or list(CONCEPT_GROUPS_INTERNAL.keys()))
            if CONCEPT_GROUPS_INTERNAL.get(m)
        ]
        concept_plan = _normalize_export_concepts(
            sel_modules, concepts, CONCEPT_GROUPS_INTERNAL
        )
        sel = [m for m in sel_modules if concept_plan.get(m)]
        out = _resolve_export_out_dir(
            out_dir=out_dir,
            database=database,
            export_format=export_format,
            create_run_subdir=create_run_subdir,
        )
        out.mkdir(parents=True, exist_ok=True)

        # Select ONE cohort up front and pass the same patient_ids to every
        # module, so all files share a consistent cohort. The native UI sends a
        # cohort contract; unsupported filters fail closed instead of silently
        # exporting the full database.
        cohort_progress_total = max(1, len(sel) + 1)

        def emit_cohort_progress(stage: str, extra: Dict[str, Any]) -> None:
            # Only aggregate counts and configuration labels are emitted; never
            # patient/stay identifiers or row-level concept payloads.
            job.emit(
                {
                    "type": "progress",
                    "phase": "cohort",
                    "current": 0,
                    "total": cohort_progress_total,
                    "module": "cohort",
                    "stage": stage,
                    "message": _COHORT_PROGRESS_MESSAGES.get(
                        stage, stage.replace("_", " ")
                    ),
                    "message_zh": _COHORT_PROGRESS_MESSAGES_ZH.get(stage),
                    **extra,
                }
            )

        cohort_info = _resolve_export_cohort(
            str(data_path),
            database,
            cohort,
            max_patients,
            api,
            progress=emit_cohort_progress,
        )
        patient_ids = cohort_info["patient_ids"]
        cohort_size = cohort_info["cohort_size"]
        sepsis_load_kwargs = dict(cohort_info.get("sepsis_load_kwargs") or {})
        resource_plan = api.plan_extraction_resources(
            database,
            sel,
            cohort_size,
            available_memory_mb=planning_mb,
        ).to_dict()
        if getattr(job, "cancel_requested", False):
            return {
                "out_dir": str(out),
                "files": [],
                "file_count": 0,
                "total_rows": 0,
                "manifest": None,
                "cancelled_at": "cohort",
            }

        job.emit(
            {
                "type": "start",
                "modules": sel,
                "out_dir": str(out),
                "concepts": {module: len(concept_plan[module]) for module in sel},
                "format": export_format,
                "max_patients": max_patients,
                "cohort_size": cohort_size,
                "cohort": cohort_info.get("cohort_report"),
                "resource_plan": resource_plan,
                "resource_budget": budget.to_manifest_dict(),
            }
        )
        job.emit(
            {
                "type": "progress",
                "phase": "cohort",
                "current": 1,
                "total": cohort_progress_total,
                "module": "cohort",
                "stage": "ready",
                "message": _COHORT_PROGRESS_MESSAGES["ready"],
                "message_zh": _COHORT_PROGRESS_MESSAGES_ZH["ready"],
                "cohort_size": cohort_size,
            }
        )

        # Mark the folder before the old manifest goes and before any module
        # file is written; only the new manifest clears it, so an interrupted
        # or cancelled export is never read as a finished one.
        try:
            begin_native_export(out)
        except NativeExportUnpublishedError as exc:
            raise ExportCohortError(
                UNPUBLISHED_CODE, {"reason": exc.reason, "message": str(exc)}
            ) from exc
        current_manifest = out / "_manifest.json"
        if current_manifest.exists() or current_manifest.is_symlink():
            if current_manifest.is_symlink() or not current_manifest.is_file():
                raise ExportCohortError(
                    "existing_export_manifest_invalid",
                    {"path": str(current_manifest)},
                )
            current_manifest.unlink()

        files: List[Dict[str, Any]] = []
        metadata_file_bindings: List[Any] = []
        definition_files: List[Dict[str, Any]] = []
        definition_payload: Optional[Dict[str, Any]] = None
        metadata_database = str(database).strip().lower()
        metadata_dictionary = load_dictionary(include_sofa2=True, source_name=metadata_database)
        metadata_source_config = load_src_cfg(metadata_database)
        metadata_class_prefixes = tuple(
            str(value).strip().lower()
            for value in metadata_source_config.class_prefix
            if str(value).strip()
        )
        total = len(sel)
        module_resource_plans: Dict[str, Dict[str, object]] = {}
        module_execution: Dict[str, Dict[str, Any]] = {}
        unmapped_schemas = []
        stay_time_upper_bounds = None
        bounded_stays = 0
        if guarded:
            from easyicu.datasource import storage_source
            from easyicu.storage_binding import child_binding

            stay_binding = child_binding(storage_source(database, data_path))
        runtime_unavailable: List[Dict[str, Any]] = []
        # Every module's source-value counts (bounds drops, non-numeric
        # values with their private per-stay ledger), for the shared
        # pre-commit gate before the root manifest (B-IMPLICIT-GATE).
        source_value_counts: Dict[str, Dict[str, Any]] = {}
        keep_cache = extraction._extraction_keep_cache_enabled()
        cache = nullcontext() if guarded else api.keep_cache(
            database=database, data_path=str(data_path), _retain_source_cache=keep_cache)
        with cache:
            for i, mod in enumerate(sel, start=1):
                if getattr(job, "cancel_requested", False):
                    break
                module_concepts = concept_plan[mod]
                try:
                    load_plan = compile_concept_load_plan(module_concepts)
                except ConceptLoadPlanError as exc:
                    raise ExportCohortError(
                        "concept_output_load_plan_invalid",
                        {
                            "module": mod,
                            "reason": exc.reason_code,
                            "position": exc.position,
                        },
                    ) from exc
                use_sofa2 = any(
                    c.startswith("sofa2") or c == "sep3_sofa2" for c in module_concepts
                )
                module_resource_plan = resource_plan if total == 1 else api.plan_extraction_resources(
                    database, [mod], cohort_size, available_memory_mb=planning_mb,
                ).to_dict()
                module_resource_plans[mod] = module_resource_plan
                # The cohort's observation window is not a scoring window: a
                # module's SOFA and SOFA-2 keep their own (``cohort_execution``).
                module_kwargs: Dict[str, Any] = subhour_load_options(mod)
                if module_resource_plan["mode"] == "patient_batches":
                    job.emit(
                        {
                            "type": "progress",
                            "phase": "resource",
                            "current": i - 1,
                            "total": total,
                            "module": mod,
                            "message": module_resource_plan.get("advisory"),
                            "message_zh": module_resource_plan.get("advisory_zh"),
                            "resource_plan": module_resource_plan,
                        }
                    )
                if _module_uses_sepsis_kwargs(list(load_plan.source_concepts)):
                    module_kwargs.update(sepsis_load_kwargs)
                from easyicu.datasource import (
                    DuckDBQueryInterrupted,
                    get_duckdb_interrupt_callback,
                )

                def unregister_cancel() -> None:
                    pass

                register_cancel = getattr(job, "register_cancel_callback", None)
                if callable(register_cancel):
                    unregister_cancel = register_cancel(
                        get_duckdb_interrupt_callback()
                    )
                try:
                    if getattr(job, "cancel_requested", False):
                        break
                    if not guarded and mod not in {"demographics", "outcome"} and stay_time_upper_bounds is None:
                        # Load the authority independently of selected outputs:
                        # outcome may be omitted or projected without los_icu.
                        stay_time_upper_bounds = _web_stay_bounds(
                            api.load_concepts, mod=mod, database=database, data_path=str(data_path),
                            patient_ids=patient_ids, batch_size=int(module_resource_plan["batch_size"]),
                        )
                        extraction._native_export_time_window_authority(
                            modules=sel, stay_time_upper_bounds=stay_time_upper_bounds,
                            required=True,
                        )
                    operation = partial(
                        _write_export_module_attempt,
                        mod=mod,
                        load_plan=load_plan,
                        module_concepts=module_concepts,
                        load_kwargs=dict(
                            concepts=list(load_plan.source_concepts),
                            database=database,
                            data_path=str(data_path),
                            use_sofa2=use_sofa2,
                            merge=True,
                            verbose=False,
                            **module_kwargs,
                        ),
                        cohort_contract=cohort_info.get("cohort_contract") or {},
                        sepsis_load_kwargs=sepsis_load_kwargs if _module_uses_sepsis_kwargs(
                            list(load_plan.source_concepts)
                        ) else {},
                        stay_time_upper_bounds=stay_time_upper_bounds,
                        export_format=export_format,
                        provenance_capture=ExtractionProvenanceCapture(),
                        database_class_prefixes=metadata_class_prefixes,
                        unmapped_schemas=unmapped_schemas,
                    )
                    size = int(module_resource_plan["batch_size"])
                    module_started = time.monotonic()
                    if guarded:
                        module_result, bounded, rss_guard[mod] = _run_guarded_web_module(
                            operation, out, patient_ids=patient_ids, size=size, budget=execution_budget,
                            binding=stay_binding, job=job, keep_cache=keep_cache,
                            progress={"module": mod, "current": i - 1, "total": total},
                        )
                        bounded_stays = max(bounded_stays, bounded)
                    else:
                        # An embedded loader may close over process-local state.
                        rss_guard[mod] = {
                            "guard_code": "in_process_unguarded",
                            "reason": (
                                "replaced_loader" if api.load_concepts is not standard_load_concepts
                                else "replaced_writer"
                            ),
                        }
                        module_result = operation(size, out, load_kwargs={
                            **operation.keywords["load_kwargs"], "patient_ids": patient_ids,
                        })
                    (
                        written, bindings, unavailable, source_records, snapshots,
                        unmapped_schemas, execution,
                    ) = module_result
                    module_execution[mod] = {
                        "planned_batches": max(1, (cohort_size + size - 1) // size),
                        **execution,
                        "wall_seconds": round(time.monotonic() - module_started, 3),
                    }
                    metadata_file_bindings.extend(
                        ColumnMetadataFileBinding.from_dict(binding) for binding in bindings
                    )
                    runtime_unavailable.extend(unavailable)
                    source_value_counts[mod] = {"source_bounds": bounds_totals(source_records)}
                    provenance_snapshots.extend(snapshots)
                except (DuckDBQueryInterrupted, extraction.ExtractionWorkerCancelled):
                    if getattr(job, "cancel_requested", False):
                        break
                    raise
                except ExportCohortError as exc:
                    if exc.error == "stay_time_upper_bounds_unavailable":
                        for entry in files:
                            (out / entry["file"]).unlink(missing_ok=True)
                    raise
                finally:
                    unregister_cancel()
                files.extend(written)
                job.emit(
                    {
                        "type": "progress",
                        "current": i,
                        "total": total,
                        "module": mod,
                        "file": written[0]["file"],
                        "rows": sum(w["rows"] for w in written),
                    }
                )

        if getattr(job, "cancel_requested", False):
            return {
                "out_dir": str(out),
                "files": files,
                "file_count": len(files),
                "total_rows": sum(f["rows"] for f in files),
                "manifest": None,
                "cancelled_at": "modules",
            }

        missing_primary_metadata = _missing_primary_metadata_concepts(
            concept_plan={module: concept_plan[module] for module in sel},
            file_bindings=metadata_file_bindings,
        )
        unavailable_concepts, unexplained_missing = (
            _classify_structurally_unavailable_concepts(
                concepts=missing_primary_metadata,
                concept_plan={module: concept_plan[module] for module in sel},
                database=database,
                published_columns=[
                    column
                    for binding in metadata_file_bindings
                    for column in binding.columns
                ],
            )
        )
        if unexplained_missing:
            raise ExportCohortError(
                "column_metadata_primary_binding_missing",
                {"concepts": unexplained_missing},
            )
        unavailable_concepts.extend(runtime_unavailable)

        if include_feature_definitions:
            definition_payload = _feature_definition_payload(
                database=database,
                data_path=str(data_path),
                export_path=out,
                concept_plan={module: concept_plan[module] for module in sel},
                files=files,
                api_module=api,
                unavailable_concepts=unavailable_concepts,
            )
            definition_files = _write_feature_definition_files(out, definition_payload)

        metadata_sidecar = ColumnMetadataSidecar(
            source_database=metadata_database,
            source_database_class_prefixes=metadata_class_prefixes,
            scope=EXPORT_PHYSICAL_SCOPE,
            files=tuple(metadata_file_bindings),
        )
        metadata_ref = write_content_addressed_sidecar(out, metadata_sidecar)

        from easyicu.synthetic_source_provenance import source_fields
        time_window_authority = extraction._native_export_time_window_authority(
            modules=sel, stay_time_upper_bounds=bounded_stays if guarded else stay_time_upper_bounds or {},
            required=True,
        )
        from easyicu.concept.provenance import ExportDataProvenance

        data_provenance = ExportDataProvenance.model_validate({
            **provenance_capture.finish(), "snapshots": provenance_snapshots,
        }).model_dump(mode="json")
        sic_clock = None
        if "sic_case_landmark" in sel:
            from easyicu.webserver.sic_export_clock import sic_export_clock

            sic_clock = sic_export_clock(
                database=metadata_database, file_bindings=metadata_file_bindings,
                time_window_authority=time_window_authority, data_provenance=data_provenance,
            )
        # The shared pre-commit gate of every publication format: a classless
        # concept with non-numeric source values refuses here, before the
        # root manifest exists; the counts published are the de-identified
        # aggregate only.
        value_publication = extraction.source_value_publication(
            source_value_counts, list(source_value_counts),
            database=metadata_database, dictionary=metadata_dictionary,
        )
        manifest = {
            "schema_version": _NATIVE_EXPORT_SCHEMA_V2,
            **source_fields(data_path),
            "export_kind": "web_module_extraction",
            "time_window_authority": time_window_authority,
            **({"canonical_physical_schema": sic_clock} if sic_clock else {}),
            "database": database,
            "data_path": str(data_path),
            "format": export_format,
            "max_patients": max_patients,
            "export_folder": {
                "path": str(out),
                "run_subdir": bool(create_run_subdir),
                "label": out.name,
            },
            "cohort_contract": cohort_info.get("cohort_contract"),
            "cohort_report": cohort_info.get("cohort_report"),
            "cohort_execution": export_cohort_execution(
                cohort_info.get("cohort_contract")
            ),
            "concept_selection": {
                "mode": (
                    "explicit" if concepts is not None else "all_in_selected_modules"
                ),
                "modules": {module: concept_plan[module] for module in sel},
            },
            "resource_plan": resource_plan,
            "module_resource_plans": module_resource_plans,
            "resource_budget": budget.to_manifest_dict(),
            "rss_guard": rss_guard,
            "concept_availability": {
                "structurally_unavailable_count": len(unavailable_concepts),
                "structurally_unavailable": unavailable_concepts,
            },
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "files": files,
            "feature_definitions": (
                {
                    "included": True,
                    "schema_version": definition_payload.get("schema_version"),
                    "record_count": definition_payload.get("record_count"),
                    "raw_lineage_scope": definition_payload.get("raw_lineage_scope"),
                    "files": definition_files,
                }
                if definition_payload
                else {"included": False}
            ),
            "column_metadata": metadata_ref.to_dict(),
            "data_provenance": data_provenance,
            **value_publication,
            # Every member below records sha256/bytes; readers then require them.
            MEMBER_INTEGRITY_KEY: dict(MEMBER_INTEGRITY_DECLARATION),
        }
        (out / "README.md").write_text(
            _render_export_readme(
                manifest, files=files, definition_files=definition_files
            ),
            encoding="utf-8",
        )
        # The shared member inventory accepts auxiliary files too. Keep the
        # table-only ``files`` inventory stable for schema and row readers.
        manifest["exported_files"] = [
            *definition_files,
            {"file": "README.md", "kind": "readme", **member_digest_record(out / "README.md")},
        ]
        (out / "_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        finish_native_export(out)
        from easyicu.synthetic_exports import record_generated_export
        record_generated_export(data_path, out, source_proof=synthetic_input_proof)
        return {
            "out_dir": str(out),
            "files": files,
            "definition_files": definition_files,
            "file_count": len(files),
            "total_rows": sum(f["rows"] for f in files),
            "manifest": "_manifest.json",
            "readme": "README.md",
            "feature_definitions": (
                "feature_definitions.json" if definition_files else None
            ),
            "feature_definitions_csv": (
                "feature_definitions.csv" if definition_files else None
            ),
            "resource_plan": resource_plan,
            "module_resource_plans": module_resource_plans,
            "resource_budget": budget.to_manifest_dict(),
            "rss_guard": rss_guard,
            # The root manifest participates in downstream content identity.
            # Runtime measurements belong to the job result only.
            "module_execution": module_execution,
            "keep_cache": keep_cache,
            "column_metadata": metadata_ref.file,
            "column_metadata_sha256": metadata_ref.sha256,
        }

    return runner


@_refuse_damaged_members
def summarize_export_workspace(raw_path: str) -> Dict[str, Any]:
    """Summarise an EasyICU module-export folder for visualization screens.

    This is the Stage-4 bridge: patient/cohort/cross-db views should consume a
    bounded, UI-safe snapshot instead of static demo numbers. The snapshot is
    intentionally compact and local-only; it reads exported module files from
    disk and returns summary tables, not raw full frames.
    """
    import json
    from easyicu.webserver.hosted import require_path

    require_path(raw_path, instance_owned=True)
    path = Path(raw_path).expanduser()
    try:
        path = path.resolve()
    except OSError:
        pass
    if not _safe_dir(path):
        return {"ok": False, "error": "not_a_directory", "path": str(path)}
    unpublished = _unpublished_export_error(path, export_only=True)
    if unpublished is not None:
        return unpublished

    manifest_path = path / "_manifest.json"
    require_path(manifest_path, instance_owned=True)
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}

    files = _export_file_inventory(path, manifest)
    module_files = {
        module: next((f for f in files if f.get("module") == module), None)
        for module in (
            "demographics",
            "outcome",
            "vitals",
            "sofa2_score",
            "sepsis3_sofa2",
        )
    }
    id_file = module_files.get("demographics") or next(
        (f for f in files if "stay_id" in (f.get("columns") or [])),
        None,
    )
    if id_file is None:
        return {
            "ok": False,
            "error": "no_stay_id",
            "path": str(path),
            "files": files,
        }
    id_frame = _read_stay_id_frame(path / str(id_file["file"]))
    if id_frame is None or id_frame.empty or "stay_id" not in id_frame.columns:
        return {
            "ok": False,
            "error": "no_stay_id",
            "path": str(path),
            "files": files,
        }
    all_stay_ids = [
        stay_id
        for stay_id in id_frame["stay_id"].map(entity_id_contract.normalize_entity_id).drop_duplicates().tolist()
        if stay_id
    ]
    total_stays = len(all_stay_ids)
    sampled_id_order = all_stay_ids[:_WORKSPACE_SAMPLE_LIMIT]
    stay_ids = set(sampled_id_order)

    selected_columns = {
        "demographics": ["stay_id", "age", "sex"],
        "outcome": ["stay_id", "death", "los_icu"],
        "vitals": ["stay_id", "charttime", "hr", "map", "spo2", "temp"],
        "sofa2_score": ["stay_id", "sofa2"],
        "sepsis3_sofa2": ["stay_id", "sep3_sofa2"],
    }
    frames: Dict[str, Any] = {}
    for module, hit in module_files.items():
        if hit:
            frames[module] = _read_export_frame(
                path / str(hit["file"]),
                columns=selected_columns[module],
                stay_ids=stay_ids,
            )

    demo = frames.get("demographics")
    if demo is None or demo.empty:
        import pandas as pd

        demo = pd.DataFrame({"stay_id": sampled_id_order})

    demo = demo.copy()
    demo["stay_id"] = demo["stay_id"].map(entity_id_contract.normalize_entity_id)
    demo = demo[demo["stay_id"].astype(str).str.len() > 0].drop_duplicates("stay_id")
    demo = demo.head(_WORKSPACE_SAMPLE_LIMIT)
    sampled_stays = len(stay_ids)
    snapshot_basis = (
        f"bounded_first_{_WORKSPACE_SAMPLE_LIMIT}_stays"
        if sampled_stays < total_stays
        else "complete_export"
    )

    outcome = _filter_by_stay(frames.get("outcome"), stay_ids)
    sofa2 = _filter_by_stay(frames.get("sofa2_score"), stay_ids)
    sepsis = _filter_by_stay(frames.get("sepsis3_sofa2"), stay_ids)
    vitals = _filter_by_stay(frames.get("vitals"), stay_ids)

    death_by_stay = _stay_bool(outcome, "death")
    los_by_stay = _stay_numeric(outcome, "los_icu", "median")
    sofa_by_stay = _stay_numeric(sofa2, "sofa2", "max")
    sep_by_stay = _stay_bool(sepsis, "sep3_sofa2", missing_false=True)
    for sid in stay_ids:
        if sepsis is not None and not sepsis.empty:
            sep_by_stay.setdefault(sid, False)

    cohort_rows = []
    for _, row in demo.iterrows():
        sid = str(row.get("stay_id", ""))
        dead = death_by_stay.get(sid)
        cohort_rows.append(
            {
                "stay_id": sid,
                "age": _num(row.get("age")),
                "sex": _clean(row.get("sex")),
                "sofa2": _num(sofa_by_stay.get(sid)),
                "los_icu": _num(los_by_stay.get(sid)),
                "outcome": (
                    "Deceased"
                    if dead is True
                    else ("Survived" if dead is False else "Unknown")
                ),
            }
        )
    table_rows = cohort_rows[:12]

    first_id = table_rows[0]["stay_id"] if table_rows else next(iter(stay_ids), "")
    patient = (
        next((r for r in table_rows if r["stay_id"] == first_id), {})
        if table_rows
        else {}
    )
    patient = {
        **patient,
        "sepsis3": bool(sep_by_stay.get(first_id)) if first_id in sep_by_stay else None,
    }

    sampled_rows = _cohort_total_rows(path, files, stay_ids)
    manifest_rows = sum(
        int(file_meta.get("rows") or 0) for file_meta in files if file_meta.get("rows")
    )
    summary = {
        "stays": total_stays,
        "total_stays": total_stays,
        "sampled_stays": sampled_stays,
        "sample_limit": _WORKSPACE_SAMPLE_LIMIT,
        "snapshot_basis": snapshot_basis,
        "modules": len({f.get("module") for f in files if f.get("module")}),
        "file_count": len(files),
        "total_rows": manifest_rows or sampled_rows,
        "sampled_rows": sampled_rows,
        "mean_age": _series_mean(demo.get("age")),
        "female_pct": _sex_pct(demo.get("sex"), "female"),
        "mortality": _bool_pct(list(death_by_stay.values())),
        "mortality_known_count": len(death_by_stay),
        "mortality_unknown_count": sampled_stays - len(death_by_stay),
        "median_los_icu": _median(list(los_by_stay.values())),
        "median_sofa2": _median(list(sofa_by_stay.values())),
        "sepsis_pct": _bool_pct(list(sep_by_stay.values())),
    }

    cohort = _cohort_summary(cohort_rows)
    cohort.update(
        {
            "total_stays": total_stays,
            "sampled_stays": sampled_stays,
            "snapshot_basis": snapshot_basis,
        }
    )
    quality = [
        _quality_row(path / str(f["file"]), f, stay_ids) for f in files if f.get("file")
    ]

    return {
        "ok": True,
        "path": str(path),
        "database": manifest.get("database"),
        "generated": manifest.get("generated"),
        "files": files,
        "summary": summary,
        "tableRows": table_rows,
        "series": _series_payload(vitals, first_id),
        "patient": patient,
        "quality": quality,
        "cohort": cohort,
    }


@_refuse_damaged_members
def summarize_crossdb_workspaces(raw_paths: List[str]) -> Dict[str, Any]:
    """Summarise two or more local export folders for Cross-DB preview.

    This is deliberately descriptive. It compares already-exported module
    snapshots and their denominators; it does not assert matched cohorts,
    formal cross-database transportability, or inferential statistics.
    """
    paths = []
    seen = set()
    for raw in raw_paths or []:
        path = str(raw or "").strip()
        if not path or path in seen:
            continue
        seen.add(path)
        paths.append(path)
    if len(paths) < 2:
        return {"ok": False, "error": "need_two_exports", "sources": []}

    sources: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    label_counts: Dict[str, int] = {}
    for path in paths:
        result = summarize_export_workspace(path)
        if not result.get("ok"):
            errors.append(
                {"path": path, "error": result.get("error"), "detail": result}
            )
            continue
        label = _crossdb_label(result)
        count = label_counts.get(label, 0) + 1
        label_counts[label] = count
        if count > 1:
            label = f"{label}-{count}"
        modules = sorted(
            {f.get("module") for f in result.get("files", []) if f.get("module")}
        )
        sources.append(
            {
                "label": label,
                "database": result.get("database"),
                "path": result.get("path"),
                "summary": result.get("summary", {}),
                "modules": modules,
                "files": len(result.get("files", [])),
            }
        )

    if errors:
        return {
            "ok": False,
            "error": "invalid_export",
            "sources": sources,
            "errors": errors,
        }
    if len(sources) < 2:
        return {"ok": False, "error": "need_two_exports", "sources": sources}

    module_sets = [set(s["modules"]) for s in sources]
    shared_modules = sorted(set.intersection(*module_sets)) if module_sets else []
    all_modules = sorted(set.union(*module_sets)) if module_sets else []
    compatibility_gate = _crossdb_compatibility_gate(
        sources, shared_modules, all_modules
    )
    if compatibility_gate["status"] != "compatible":
        return {
            "ok": False,
            "error": "crossdb_incompatible",
            "source_count": len(sources),
            "sources": sources,
            "shared_modules": shared_modules,
            "all_modules": all_modules,
            "compatibility_gate": compatibility_gate,
        }

    rows = []
    comparable_metrics = set(compatibility_gate["comparable_metrics"])
    for key, label, digits, dependency in [
        ("stays", "Stays", 0, "demographics"),
        ("modules", "Modules", 0, None),
        ("total_rows", "Rows", 0, None),
        ("mean_age", "Mean age", 1, "demographics"),
        ("female_pct", "Female %", 1, "demographics"),
        ("mortality", "Mortality %", 1, "outcome"),
        ("sepsis_pct", "Sepsis-3 %", 1, "sepsis3_sofa2"),
        ("median_sofa2", "Median SOFA-2", 1, "sofa2_score"),
    ]:
        if dependency and key not in comparable_metrics:
            continue
        values = [s["summary"].get(key) for s in sources]
        numeric = [float(v) for v in values if isinstance(v, (int, float))]
        delta = (
            round(max(numeric) - min(numeric), digits) if len(numeric) >= 2 else None
        )
        rows.append(
            {
                "key": key,
                "label": label,
                "values": values,
                "delta": delta,
                "comparison": "descriptive_range",
            }
        )

    return {
        "ok": True,
        "source_count": len(sources),
        "sources": sources,
        "rows": rows,
        "shared_modules": shared_modules,
        "all_modules": all_modules,
        "compatibility_gate": compatibility_gate,
    }


def _crossdb_compatibility_gate(
    sources: List[Dict[str, Any]],
    shared_modules: List[str],
    all_modules: List[str],
) -> Dict[str, Any]:
    shared = set(shared_modules)
    required_core = {"demographics", "outcome"}
    optional_modules = {"sepsis3_sofa2", "sofa2_score", "vitals"}
    reasons: List[Dict[str, Any]] = []
    checks: List[Dict[str, Any]] = []

    enough_sources = len(sources) >= 2
    checks.append(
        {
            "id": "source_count",
            "passed": enough_sources,
            "value": len(sources),
            "minimum": 2,
        }
    )
    if not enough_sources:
        reasons.append(
            {
                "id": "need_two_exports",
                "detail": "At least two valid exports are required.",
            }
        )

    denominators = [
        {"label": s.get("label"), "stays": (s.get("summary") or {}).get("stays")}
        for s in sources
    ]
    denominator_ok = all(
        isinstance(row["stays"], (int, float)) and row["stays"] > 0
        for row in denominators
    )
    checks.append(
        {"id": "denominator_present", "passed": denominator_ok, "sources": denominators}
    )
    if not denominator_ok:
        reasons.append({"id": "missing_denominator", "sources": denominators})

    missing_core = sorted(required_core - shared)
    checks.append(
        {
            "id": "core_modules_shared",
            "passed": not missing_core,
            "required_modules": sorted(required_core),
            "shared_modules": shared_modules,
            "missing_modules": missing_core,
        }
    )
    if missing_core:
        per_source = [
            {
                "label": s.get("label"),
                "missing_core_modules": sorted(
                    required_core - set(s.get("modules") or [])
                ),
            }
            for s in sources
        ]
        reasons.append(
            {
                "id": "core_modules_not_shared",
                "missing_shared_modules": missing_core,
                "sources": per_source,
            }
        )

    comparable_metrics = ["stays", "mean_age", "female_pct", "mortality"]
    if "sepsis3_sofa2" in shared:
        comparable_metrics.append("sepsis_pct")
    if "sofa2_score" in shared:
        comparable_metrics.append("median_sofa2")

    warnings = []
    missing_optional = sorted((optional_modules & set(all_modules)) - shared)
    if missing_optional:
        warnings.append(
            {
                "id": "optional_modules_not_shared",
                "modules": missing_optional,
                "effect": "dependent metrics are omitted from descriptive rows",
            }
        )

    compatible = all(check["passed"] for check in checks)
    return {
        "status": "compatible" if compatible else "incompatible",
        "comparison_mode": "descriptive_only",
        "matched_cohort": False,
        "matched_cohort_ready": False,
        "descriptive_only": True,
        "inferential_statistics_allowed": False,
        "claim_level": "preview_not_reportable",
        "checks": checks,
        "reasons": reasons,
        "warnings": warnings,
        "comparable_metrics": comparable_metrics if compatible else [],
    }


@_refuse_damaged_members
def describe_export_source(raw_path: str) -> Dict[str, Any]:
    """Return a compact registry-safe description of an export folder.

    Unlike :func:`summarize_export_workspace`, this reads only manifest metadata,
    parquet/csv schemas, and a stay-id column only when no manifest denominator
    is available. It does not load full export tables for registry rendering.
    """
    from easyicu.webserver.hosted import require_path

    require_path(raw_path, instance_owned=True)
    path = Path(raw_path).expanduser()
    try:
        path = path.resolve()
    except OSError:
        pass
    if not _safe_dir(path):
        return {"ok": False, "error": "not_a_directory", "path": str(path)}
    unpublished = _unpublished_export_error(path)
    if unpublished is not None:
        return unpublished

    from easyicu.synthetic_source_provenance import source_description, source_fields
    synthetic = source_description(path)
    if synthetic is not None:
        return synthetic
    manifest = _read_export_manifest(path)

    files = _export_file_inventory(path, manifest)
    if not files:
        return {"ok": False, "error": "no_export_files", "path": str(path), "files": []}

    modules = sorted({f.get("module") for f in files if f.get("module")})
    label = str(manifest.get("database") or path.name or "local").upper()
    manifest_stays = _manifest_stay_count(manifest)
    stay_ids = None if manifest_stays is not None else _fast_stay_ids(path, files)
    summary = {
        "stays": (
            manifest_stays
            if manifest_stays is not None
            else (len(stay_ids) if stay_ids is not None else None)
        ),
        "modules": len(modules),
        "file_count": len(files),
        "total_rows": sum(int(f.get("rows") or 0) for f in files),
    }
    return {
        "ok": True,
        "path": str(path),
        "label": label,
        "database": manifest.get("database"),
        **source_fields(path),
        "generated": manifest.get("generated") or manifest.get("exported_at"),
        "modules": modules,
        "files": files,
        "summary": summary,
    }


@_refuse_damaged_members
def describe_source_tables(raw_path: str, *, planning_metadata_only: bool = False) -> Dict[str, Any]:
    """The tables and modules of a source folder, reading no table's rows.

    A run start needs only that the bound folder still holds tables, and its
    scope default only their modules. :func:`describe_export_source` also
    counts each CSV's rows by reading it through, which on a raw source folder
    took minutes (SICdb's 14 GB ``data_float_h.csv``) before the run's job
    existed and the page could show any step.
    """
    from easyicu.webserver.hosted import require_path

    require_path(raw_path, instance_owned=True)
    path = Path(raw_path).expanduser()
    try:
        path = path.resolve()
    except OSError:
        pass
    if not _safe_dir(path):
        return {"ok": False, "error": "not_a_directory", "path": str(path)}
    unpublished = _unpublished_export_error(path)
    if unpublished is not None:
        return unpublished

    # Native planning needs only the manifest and its digest-bound column
    # sidecar. Do not inspect Parquet footers or snapshot patient-bearing files.
    if os.path.lexists(path / "_manifest.json"):
        from easyicu.webserver.raw_preparation_dependencies import native_planning_metadata
        try:
            native = native_planning_metadata(export_path=path)
            if native is None:
                raise ValueError("native metadata unavailable")
            files = [{"file": item["file"], "module": item["module"],
                      "columns": list(dict.fromkeys((item["identity_column"], *item["time_columns"],
                          *(column["column"] for column in item["declared_columns"]))))}
                     for item in native["files"]]
            return {"ok": True, "path": str(path), "label": native["database"].upper(),
                    "database": native["database"], "modules": sorted({item["module"] for item in files}),
                    "files": files,
                    **(native.get("export_facts", {}) if planning_metadata_only else {})}
        except ExportCohortError as exc:
            return {"ok": False, **exc.detail, "files": []}
        except (OSError, ValueError, RuntimeError) as exc:
            return {"ok": False, "path": str(path),
                    "error": getattr(exc, "code", "research_pipeline_planning_native_metadata_invalid"), "files": []}

    if not planning_metadata_only:
        from easyicu.synthetic_source_provenance import source_description
        synthetic = source_description(path)
        if synthetic is not None:
            return synthetic
    manifest = _read_export_manifest(path)
    files = _export_file_inventory(path, manifest, count_rows=False, read_columns=False)
    if not files:
        return {"ok": False, "error": "no_export_files", "path": str(path), "files": []}
    return {
        "ok": True,
        "path": str(path),
        "label": str(manifest.get("database") or path.name or "local").upper(),
        "database": manifest.get("database"),
        "modules": sorted({f.get("module") for f in files if f.get("module")}),
        "files": files,
        **(_planning_export_facts(manifest) if planning_metadata_only else {}),
    }


def _planning_export_facts(
    manifest: Dict[str, Any], *, concepts: Optional[list[str]] = None,
    manifest_sha256: Optional[str] = None,
) -> dict:
    """Project the recorded export facts without scanning any table data."""
    if not manifest:
        return {}
    members = _manifest_file_entries(manifest)
    if concepts is None:
        concepts = sorted({
            concept for entry in members
            for concept in (entry["concept_ids"] if isinstance(entry.get("concept_ids"), list) else [])
            if isinstance(concept, str) and concept
        })
    if manifest_sha256 is None:
        manifest_sha256 = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    content_digest = manifest.get("content_digest") or manifest.get("content_sha256")
    if not content_digest and members and all(
        re.fullmatch(r"[a-f0-9]{64}", str(entry.get("sha256") or "")) for entry in members
    ):
        # A manifest that pins every member can also identify identical copies.
        content_digest = manifest_sha256
    return {
        "generated": manifest.get("generated") or manifest.get("exported_at"),
        "version": manifest.get("version") or manifest.get("reference_release"),
        "summary": {"stays": _manifest_stay_count(manifest)},
        "concepts": concepts,
        "manifest_sha256": manifest_sha256,
        "content_digest": content_digest,
        **({"complete": manifest["complete"]} if type(manifest.get("complete")) is bool else {}),
    }


def _research_pipeline_intake_diagnostic(exc: BaseException) -> Dict[str, Any]:
    """Publish owner codes and remedies, never exception text or private names."""

    code = getattr(exc, "code", None)
    if not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,79}", code):
        code = "export_package_unreadable"
    if code == "export_time_window_unbounded":
        return {
            "intake_error_code": code,
            "intake_error_message": "This export was made by an earlier version of EasyICU that did not limit measurements to each ICU stay. Export the data again, then run the study.",
        }
    messages = {
        "export_manifest_json_invalid": "The export manifest is not valid UTF-8 JSON.",
        "export_manifest_missing": "The export manifest could not be read.",
        "manifest_marker_invalid": "The export manifest must be a regular file.",
        "manifest_marker_missing": "The export package has no supported manifest.",
        "manifest_concept_ids_invalid": (
            "Manifest concept_ids must contain unique non-empty strings. Data files "
            "require this declaration unless explicitly marked as zero-row structural placeholders."
        ),
        "manifest_file_missing": "A manifest-listed package member is missing.",
        "manifest_path_escape": "A manifest member must name a file within the export package.",
        "manifest_file_symlink": "A manifest member must not traverse a symbolic link.",
        "manifest_file_mutated": "A package member changed during intake validation.",
        "manifest_format_invalid": "The manifest or a package member declares an unsupported format.",
        "manifest_schema_invalid": "The export manifest schema is unsupported.",
        "manifest_row_count_mismatch": "A package member's row count differs from the manifest.",
        "column_metadata_required": "The export package requires column metadata.",
        "column_metadata_digest_mismatch": "Column metadata differs from its recorded digest.",
        "export_package_unreadable": "One or more export package files could not be read.",
    }
    message = messages.get(code, f"The export package failed intake contract {code}.")
    if code in {"export_member_integrity_failed", "export_member_unreadable"}:
        # Exactly "integrity unrecorded · re-export to verify" when no digest
        # was ever recorded (supervisor ruling: v0.1.x web exports).
        message = refusal_message(exc) + "."
    detail: Dict[str, Any] = {
        "intake_error_code": code,
        "intake_error_message": (
            f"{message} Check the package contract and prepare a current export "
            "from the source database if its contents are incomplete or outdated."
        ),
    }
    member = getattr(exc, "member", None)
    if isinstance(member, str) and member:
        # These are public package-format names. Arbitrary relative names can
        # still contain private identifiers; absolute/Windows paths and control
        # characters must not be reflected either. Keep an exact digest coordinate
        # for every other member instead of guessing which filenames are safe.
        if member in {
            *_MODULE_MANIFESTS,
            *_EXPORT_METADATA_FILES,
            "column_metadata.json",
        }:
            detail["intake_member"] = member
        else:
            detail["intake_member_sha256"] = hashlib.sha256(
                member.encode("utf-8", errors="surrogatepass")
            ).hexdigest()
    return detail


def validate_research_pipeline_source(
    raw_path: str,
    *,
    database: Any,
    expected_binding: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Bind a pipeline launch to one prepared, manifest-backed data package."""

    path = Path(raw_path).expanduser()
    try:
        path = path.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ExportCohortError("research_pipeline_source_not_found") from exc
    if not path.is_dir():
        raise ExportCohortError("research_pipeline_source_not_directory")

    requested = str(database or "").strip()
    if not requested:
        raise ExportCohortError("research_pipeline_database_required")
    try:
        requested_database = normalize_database_key(requested)
    except KeyError as exc:
        raise ExportCohortError(
            "research_pipeline_database_unknown",
            {"database": requested},
        ) from exc

    if prepared_export_manifest_path(path) is None:
        raw_files = sorted(
            item.suffix.lower()
            for item in path.iterdir()
            if item.is_file()
            and item.suffix.lower() in {".csv", ".xlsx", ".xls"}
        )
        raise ExportCohortError(
            "research_pipeline_manifest_required",
            {"raw_file_types": sorted(set(raw_files))},
        )

    from easyicu.research_agent.intake.export_package import (
        ExportPackageError,
        inspect_export_layout,
        open_export_package,
    )

    try:
        # Also refuse pre-v2 packages at run binding, before either planning
        # or execution. The metadata-only check never clips historical rows.
        inspect_export_layout(path, require_time_window=True)
        with open_export_package(path) as package:
            try:
                manifest_database = normalize_database_key(package.database)
            except KeyError as exc:
                raise ExportCohortError(
                    "research_pipeline_manifest_database_unknown",
                    {"database": package.database},
                ) from exc
            if manifest_database != requested_database:
                raise ExportCohortError(
                    "research_pipeline_database_mismatch",
                    {
                        "requested_database": requested_database,
                        "manifest_database": manifest_database,
                    },
                )
            binding = {
                "schema_version": "easyicu.web-prepared-package-binding/1",
                "database": requested_database,
                "package_kind": package.manifest_kind,
                "export_authority_sha256": package.authority_sha256,
                "column_metadata_sha256": package.column_metadata_sha256,
                "feature_definitions_sha256": package.feature_definitions_sha256,
                "source_seal_kind": package.source_seal_kind,
                "manifest": {
                    "relative_path": package.manifest_path.name,
                    "sha256": package.manifest_sha256,
                    "size_bytes": package.manifest_path.stat().st_size,
                },
                "files": [
                    {
                        "relative_path": item.relative_path,
                        "sha256": item.identity.sha256,
                        "size_bytes": item.identity.size,
                        # Only an unrecorded member adds the key, so bindings
                        # of verified packages keep their stored digest.
                        **({"integrity": item.integrity}
                           if item.integrity != INTEGRITY_VERIFIED else {}),
                    }
                    for item in sorted(package.files, key=lambda value: value.relative_path)
                ],
            }
    except ExportCohortError:
        raise
    except (ExportPackageError, FileNotFoundError, OSError, ValueError) as exc:
        if getattr(exc, "code", None) == "export_time_window_unbounded":
            raise ExportCohortError(
                exc.code, _research_pipeline_intake_diagnostic(exc)
            ) from exc
        if expected_binding is not None:
            raise ExportCohortError(
                "research_pipeline_package_binding_changed",
                {
                    "expected_binding_sha256": expected_binding.get(
                        "binding_sha256"
                    ),
                    "observed_binding_sha256": None,
                },
            ) from exc
        raise ExportCohortError(
            "research_pipeline_manifest_invalid", _research_pipeline_intake_diagnostic(exc)
        ) from exc

    binding["binding_sha256"] = hashlib.sha256(
        json.dumps(
            binding,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if expected_binding is not None and dict(expected_binding) != binding:
        raise ExportCohortError(
            "research_pipeline_package_binding_changed",
            {
                "expected_binding_sha256": expected_binding.get("binding_sha256"),
                "observed_binding_sha256": binding["binding_sha256"],
            },
        )

    return {
        "ok": True,
        "path": str(path),
        "binding": binding,
    }


def prepared_export_manifest_path(path: Path) -> Optional[Path]:
    """Return the export-package manifest in ``path``, or None if absent.

    One public answer to "is this directory a prepared EasyICU export package
    rather than a converted raw database", so callers stop re-listing the
    marker filenames.
    """

    for name in _MODULE_MANIFESTS:
        candidate = path / name
        if candidate.exists():
            return candidate
    return None


def read_prepared_export_manifest(raw_path: str) -> Optional[Dict[str, Any]]:
    """The manifest of the prepared export at ``raw_path``, or None.

    None when the path is not a readable directory or carries no readable
    manifest (a raw database folder, for one): callers that require a
    prepared package refuse through their own validation.
    """

    try:
        path = Path(raw_path).expanduser().resolve(strict=True)
    except (FileNotFoundError, OSError, RuntimeError):
        return None
    if not path.is_dir():
        return None
    manifest = _read_export_manifest(path)
    return manifest or None


def _read_export_manifest(path: Path) -> Dict[str, Any]:
    import json
    from easyicu.webserver.hosted import require_path

    if unpublished_reason(path) == REASON_IN_PROGRESS:
        return {}  # an interrupted extraction: never a readable manifest
    for name in ("_manifest.json", "easyicu_export_manifest.json"):
        manifest_path = path / name
        require_path(manifest_path, instance_owned=True)
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        if isinstance(manifest, dict):
            manifest["_manifest_file"] = name
            return manifest
    return {}


def _manifest_file_entries(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    files = manifest.get("files")
    if isinstance(files, list):
        return [dict(row) for row in files if isinstance(row, dict) and row.get("file")]

    # Older full exports wrote ``easyicu_export_manifest.json`` with a short
    # ``modules`` list. Only listed members belong to that published export.
    modules = manifest.get("modules")
    if not isinstance(modules, list):
        return []
    out: List[Dict[str, Any]] = []
    for row in modules:
        if not isinstance(row, dict) or not row.get("file"):
            continue
        entry = dict(row)
        if "module" not in entry and row.get("group"):
            entry["module"] = row.get("group")
        out.append(entry)
    return out


def _manifest_stay_count(manifest: Dict[str, Any]) -> Optional[int]:
    cohort_report = manifest.get("cohort_report")
    if isinstance(cohort_report, dict):
        for key in ("selected", "cohort_size", "stays"):
            value = _positive_int(cohort_report.get(key))
            if value is not None:
                return value
    for key in ("patient_count", "cohort_size", "stays"):
        value = _positive_int(manifest.get(key))
        if value is not None:
            return value
    return None


def _positive_int(value: Any) -> Optional[int]:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _export_file_inventory(
    path: Path, manifest: Dict[str, Any], *, count_rows: bool = True, read_columns: bool = True
) -> List[Dict[str, Any]]:
    from easyicu.webserver.hosted import require_path

    manifest_files = {
        f.get("file"): f for f in _manifest_file_entries(manifest) if f.get("file")
    }
    out: List[Dict[str, Any]] = []
    is_export = any((path / name).is_file() for name in _MODULE_MANIFESTS)
    authority: Optional[Dict[str, Any]] = None
    if is_export:
        # The manifest is authoritative: a listed member that is missing
        # refuses instead of leaving a silently smaller export.
        authority = {k: v for k, v in manifest.items() if k != "_manifest_file"}
        if not authority:
            authority = load_published_manifest(path)
        require_listed_members_present(path, authority)
    for f in sorted(path.iterdir(), key=lambda p: p.name):
        require_path(f, instance_owned=True)
        if (
            f.name.startswith(".")
            or f.name in _MODULE_MANIFESTS
            or f.name in _EXPORT_METADATA_FILES
            or not f.is_file()
        ):
            continue
        if f.suffix.lower() not in {".csv", ".parquet", ".xlsx"}:
            continue
        integrity = None
        if is_export:
            # Size + SHA-256 against the published manifest (memoised per file).
            # A converted source folder has no export manifest: its tables are
            # governed by the source contract, not by export publication.
            integrity = verify_member_integrity(path, f, manifest=authority)
        meta = dict(manifest_files.get(f.name, {}))
        if integrity is not None:
            meta["integrity"] = integrity
        if "file" not in meta:
            meta["file"] = f.name
        if "module" not in meta:
            meta["module"] = _infer_export_module(f)
        if "rows" not in meta and count_rows:
            meta["rows"] = _count_rows(f)
        meta["columns"] = _read_columns(f) if read_columns else []
        out.append(meta)
    return out


def _infer_export_module(path: Path) -> str:
    stem = path.stem
    try:
        from easyicu.concept import catalog as concept_catalog

        groups = sorted(concept_catalog.CONCEPT_GROUPS_INTERNAL, key=len, reverse=True)
    except Exception:
        groups = []
    for group in groups:
        if (
            stem == group
            or stem.startswith(group + "_")
            or stem.startswith(group + "__")
        ):
            return group
    return stem.split("__", 1)[0]


def _fast_stay_count(path: Path, files: List[Dict[str, Any]]) -> Optional[int]:
    stay_ids = _fast_stay_ids(path, files)
    return len(stay_ids) if stay_ids is not None else None


def _fast_stay_ids(path: Path, files: List[Dict[str, Any]]) -> Optional[set[str]]:
    hit = next((f for f in files if f.get("module") == "demographics"), None)
    if hit is None:
        hit = next(
            (
                f
                for f in files
                if entity_id_contract.resolve_entity_id_column(f.get("columns") or [])
            ),
            None,
        )
    if hit is None:
        return None
    return _read_stay_ids(path / str(hit["file"]))


def _crossdb_label(result: Dict[str, Any]) -> str:
    db = str(result.get("database") or "").strip()
    if db:
        return db.upper()
    path = Path(str(result.get("path") or "local"))
    return path.name or "local"


def _read_export_frame(
    path: Path,
    *,
    columns: Optional[List[str]] = None,
    stay_ids: Optional[set[str]] = None,
) -> Any:
    """Read export columns with the stay key under the canonical ``stay_id``.

    Callers name the stay key ``stay_id``; an export keeps its database's own
    key (eICU ``patientunitstayid`` ...). Reading by the canonical name alone
    found no key in such a file, so every module frame came back empty and the
    eICU patient/cohort views showed blank ages, scores and outcomes.
    """

    canonical = entity_id_contract.CANONICAL_ENTITY_ID
    entity_column = entity_id_contract.resolve_entity_id_column(_read_columns(path)) or canonical
    requested = (
        None if columns is None
        else [entity_column if column == canonical else column for column in columns]
    )
    frame = _read_export_projection(
        path, columns=requested, stay_ids=stay_ids, entity_column=entity_column,
    )
    if entity_column != canonical and entity_column in getattr(frame, "columns", ()):
        frame = frame.rename(columns={entity_column: canonical})
    return frame


def _read_stay_id_frame(
    path: Path,
    *,
    stay_ids: Optional[set[str]] = None,
) -> Any:
    """Read one export file's stay key under the canonical ``stay_id`` name.

    Exports retain the source database's stay key (``patientunitstayid``,
    ``icustay_id``, ``admissionid``, ``caseid``); the entity-id contract owns
    which column that is, so every stay-level reader sees one column name.
    """

    entity_column = (
        entity_id_contract.resolve_entity_id_column(_read_columns(path))
        or entity_id_contract.CANONICAL_ENTITY_ID
    )
    frame = _read_export_projection(
        path,
        columns=[entity_column],
        stay_ids=stay_ids,
        entity_column=entity_column,
    )
    if (
        entity_column != entity_id_contract.CANONICAL_ENTITY_ID
        and entity_column in frame.columns
    ):
        frame = frame.rename(
            columns={entity_column: entity_id_contract.CANONICAL_ENTITY_ID}
        )
    return frame


def _read_export_projection(
    path: Path,
    *,
    columns: Optional[List[str]],
    stay_ids: Optional[set[str]],
    entity_column: str = "stay_id",
) -> Any:
    """Read projected export columns, pushing a bounded stay filter when set."""
    import pandas as pd

    suffix = path.suffix.lower()
    available = _read_columns(path)
    selected = (
        [column for column in columns if column in available]
        if columns is not None
        else list(available)
    )
    if (
        stay_ids is not None
        and entity_column in available
        and entity_column not in selected
    ):
        selected.insert(0, entity_column)
    if not selected:
        return pd.DataFrame()
    if stay_ids is not None and not stay_ids:
        return pd.DataFrame(columns=selected)

    if suffix == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.compute as pc
            import pyarrow.dataset as ds

            dataset = ds.dataset(path, format="parquet")
            filter_expression = None
            if stay_ids is not None:
                if entity_column not in dataset.schema.names:
                    return pd.DataFrame(columns=selected)
                field_type = dataset.schema.field(entity_column).type
                values = pc.cast(pa.array(sorted(stay_ids)), field_type)
                filter_expression = ds.field(entity_column).isin(values)
            return dataset.to_table(
                columns=selected,
                filter=filter_expression,
            ).to_pandas()
        except Exception:
            return _read_export_frame_duckdb(
                path,
                selected,
                stay_ids=stay_ids,
                source="parquet",
                entity_column=entity_column,
            )
    if suffix == ".csv":
        return _read_export_frame_duckdb(
            path,
            selected,
            stay_ids=stay_ids,
            source="csv",
            entity_column=entity_column,
        )
    frame = pd.read_excel(path, usecols=selected)
    if stay_ids is not None and entity_column in frame.columns:
        frame = frame[frame[entity_column].map(entity_id_contract.normalize_entity_id).isin(stay_ids)].copy()
    return frame


def read_export_projection(
    path: Path,
    *,
    columns: Optional[List[str]] = None,
    stay_ids: Optional[set[str]] = None,
    entity_column: str = "stay_id",
) -> Any:
    """Public, projected export reader for bounded webserver owners.

    A file-level reader: its parent package must be published (no in-progress
    marker, a native or legacy root manifest).
    """

    # One absolute path at the entry: a caller-relative path is never joined
    # to its root twice.
    path = Path(path).absolute()
    require_published_export_package(path.parent)
    verify_member_integrity(path.parent, path)
    return _read_export_projection(
        path,
        columns=columns,
        stay_ids=stay_ids,
        entity_column=entity_column,
    )


def _read_export_frame_duckdb(
    path: Path,
    columns: List[str],
    *,
    stay_ids: Optional[set[str]],
    source: str,
    entity_column: str = "stay_id",
) -> Any:

    projection = ", ".join(
        f'"{column.replace(chr(34), chr(34) * 2)}"' for column in columns
    )
    reader = (
        "read_parquet(?)" if source == "parquet" else "read_csv_auto(?, header=true)"
    )
    query = f"SELECT {projection} FROM {reader}"
    params: List[Any] = [str(path)]
    if stay_ids is not None:
        escaped_entity = entity_column.replace('"', '""')
        query += f' WHERE CAST("{escaped_entity}" AS VARCHAR) IN (SELECT UNNEST(?))'
        params.append(sorted(stay_ids))
    connection = duckdb_spill.connect(database=":memory:")
    try:
        return connection.execute(query, params).fetch_df()
    finally:
        connection.close()


def _read_columns(path: Path) -> List[str]:
    """Header of one data file; an unreadable file raises, never reads as empty."""
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".xlsx", ".parquet"}:
        return []
    try:
        import pandas as pd

        if suffix == ".csv":
            return list(pd.read_csv(path, nrows=0).columns)
        if suffix == ".xlsx":
            return list(pd.read_excel(path, nrows=0).columns)
        import pyarrow.parquet as pq

        return list(pq.ParquetFile(path).schema_arrow.names)
    except Exception as exc:
        raise member_unreadable(path, exc) from exc


def _count_rows(path: Path) -> int:
    """Row count of one data file; an unreadable file raises, never counts 0."""
    try:
        if path.suffix.lower() == ".csv":
            with path.open("rb") as fh:
                return max(sum(1 for _ in fh) - 1, 0)
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            return int(pq.ParquetFile(path).metadata.num_rows)
        return int(_read_export_frame(path).shape[0])
    except ExportMemberUnreadableError:
        raise
    except Exception as exc:
        raise member_unreadable(path, exc) from exc


def _read_stay_ids(
    path: Path,
    stay_ids: Optional[set[str]] = None,
) -> Optional[set[str]]:
    try:
        frame = _read_stay_id_frame(path, stay_ids=stay_ids)
    except ExportMemberUnreadableError:
        raise
    except Exception as exc:
        raise member_unreadable(path, exc) from exc
    if "stay_id" not in frame.columns:
        return None
    return {sid for sid in frame["stay_id"].map(entity_id_contract.normalize_entity_id).dropna().astype(str) if sid}


def _clean(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


def _num(value: Any) -> Optional[float]:
    try:
        import pandas as pd

        if pd.isna(value):
            return None
        return round(float(value), 3)
    except (TypeError, ValueError):
        return None


def _filter_by_stay(frame: Any, stay_ids: set[str]) -> Any:
    if frame is None or frame.empty or "stay_id" not in frame.columns:
        return frame
    tmp = frame.copy()
    tmp["stay_id"] = tmp["stay_id"].map(entity_id_contract.normalize_entity_id)
    return tmp[tmp["stay_id"].isin(stay_ids)]


def _truthy(value: Any) -> Optional[bool]:
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except Exception:
        pass
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    try:
        numeric = float(text)
    except ValueError:
        return None
    if numeric == 1:
        return True
    if numeric == 0:
        return False
    return None


def _stay_bool(frame: Any, column: str, missing_false: bool = False) -> Dict[str, bool]:
    from easyicu.webserver.cohort_parquet import StayReductions

    if isinstance(frame, StayReductions):
        flags = dict(frame.flags.get(column, {}))
        if missing_false and column in frame.columns:
            for sid in sorted(frame.entities):
                flags.setdefault(sid, False)
        return flags
    if (
        frame is None
        or frame.empty
        or "stay_id" not in frame.columns
        or column not in frame.columns
    ):
        return {}
    out: Dict[str, bool] = {}
    for sid, vals in frame.groupby("stay_id")[column]:
        flags = [_truthy(v) for v in vals]
        if missing_false:
            flags = [False if v is None else v for v in flags]
        flags = [v for v in flags if v is not None]
        if flags:
            out[str(sid)] = any(flags)
    return out


def _stay_numeric(frame: Any, column: str, mode: str) -> Dict[str, float]:
    from easyicu.webserver.cohort_parquet import StayReductions

    if isinstance(frame, StayReductions):
        return dict(frame.numeric.get((column, mode), {}))
    if (
        frame is None
        or frame.empty
        or "stay_id" not in frame.columns
        or column not in frame.columns
    ):
        return {}
    numeric = frame[["stay_id", column]].copy()
    import pandas as pd

    numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    numeric = numeric.dropna(subset=[column])
    if numeric.empty:
        return {}
    grouped = numeric.groupby("stay_id")[column]
    values = grouped.max() if mode == "max" else grouped.median()
    return {str(k): float(v) for k, v in values.items()}


def _series_mean(series: Any) -> Optional[float]:
    vals = _numeric_values(series)
    return round(sum(vals) / len(vals), 2) if vals else None


def _median(vals: List[Any]) -> Optional[float]:
    xs = sorted(v for v in (_num(v) for v in vals) if v is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    val = xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2
    return round(val, 2)


def _numeric_values(series: Any) -> List[float]:
    if series is None:
        return []
    vals = []
    for v in series:
        n = _num(v)
        if n is not None:
            vals.append(float(n))
    return vals


def _sex_pct(series: Any, target: str) -> Optional[float]:
    if series is None:
        return None
    vals = [str(v).lower() for v in series if _clean(v)]
    if not vals:
        return None
    hits = sum(1 for v in vals if target in v or (target == "female" and v == "f"))
    return round(hits / len(vals) * 100, 1)


def _bool_pct(vals: List[Any]) -> Optional[float]:
    flags = [v for v in vals if v is not None]
    if not flags:
        return None
    return round(sum(1 for v in flags if v) / len(flags) * 100, 1)


def _cohort_summary(table_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    survived = [r for r in table_rows if r.get("outcome") == "Survived"]
    deceased = [r for r in table_rows if r.get("outcome") == "Deceased"]

    def mean(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
        vals = [r.get(key) for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    characteristics = [
        [
            "Age, mean",
            mean(table_rows, "age"),
            mean(survived, "age"),
            mean(deceased, "age"),
        ],
        [
            "SOFA-2, mean",
            mean(table_rows, "sofa2"),
            mean(survived, "sofa2"),
            mean(deceased, "sofa2"),
        ],
        [
            "ICU LOS, mean",
            mean(table_rows, "los_icu"),
            mean(survived, "los_icu"),
            mean(deceased, "los_icu"),
        ],
    ]
    return {
        "survived": len(survived),
        "deceased": len(deceased),
        "characteristics": characteristics,
    }


def _cohort_total_rows(
    path: Path, files: List[Dict[str, Any]], stay_ids: set[str]
) -> int:
    total = 0
    for file_meta in files:
        file_name = file_meta.get("file")
        if not file_name:
            continue
        total += _count_matching_stay_rows(path / str(file_name), stay_ids)
    return total


def _count_matching_stay_rows(path: Path, stay_ids: set[str]) -> int:
    try:
        frame = _read_stay_id_frame(path, stay_ids=stay_ids)
    except ExportMemberUnreadableError:
        raise
    except Exception as exc:
        raise member_unreadable(path, exc) from exc
    if "stay_id" not in frame.columns:
        return 0
    return int(frame["stay_id"].map(entity_id_contract.normalize_entity_id).isin(stay_ids).sum())


def _quality_row(
    path: Path, file_meta: Dict[str, Any], stay_ids: set[str]
) -> Dict[str, Any]:
    module = file_meta.get("module")
    rows = int(file_meta.get("rows") or 0)
    denominator = len(stay_ids)
    file_stays = _read_stay_ids(path, stay_ids=stay_ids)
    unique_stays = len(file_stays & stay_ids) if file_stays is not None else None
    coverage = (
        round(unique_stays / denominator * 100, 1)
        if denominator and unique_stays is not None
        else None
    )
    if coverage is None:
        status = "unknown"
    elif _is_presence_rate_module(module):
        status = "neutral"
    else:
        status = "ok" if coverage >= 80 else ("warn" if coverage >= 50 else "bad")
    return {
        "module": module,
        "metric_kind": _presence_rate_kind(module) or "coverage",
        "file": file_meta.get("file"),
        "rows": rows,
        "columns": len(file_meta.get("columns") or []),
        "unique_stays": unique_stays,
        "coverage_pct": coverage,
        "coverage_basis": "unique_stay_id_intersection",
        "denominator": denominator,
        "status": status,
    }


def _series_payload(vitals: Any, stay_id: str) -> List[Dict[str, Any]]:
    if vitals is None or vitals.empty or "stay_id" not in vitals.columns:
        return []
    one = vitals[vitals["stay_id"].astype(str) == str(stay_id)].copy()
    if "charttime" in one.columns:
        one = one.sort_values("charttime")
    specs = [
        ("hr", "Heart rate", "bpm"),
        ("map", "MAP", "mmHg"),
        ("spo2", "SpO2", "%"),
        ("temp", "Temp", "deg C"),
    ]
    out = []
    for col, name, unit in specs:
        if col not in one.columns:
            continue
        vals = _numeric_values(one[col].head(12))
        if vals:
            out.append(
                {
                    "key": col,
                    "name": name,
                    "unit": unit,
                    "current": vals[-1],
                    "values": vals,
                }
            )
    return out


#: A fresh PhysioNet download keeps its tables in module folders (MIMIC-IV
#: ``hosp/`` and ``icu/``), sometimes under a version folder (``3.1/hosp``).
#: The converter walks the whole tree; the scan looks this deep, no deeper.
_RAW_SCAN_DEPTH = 2
_RAW_SCAN_MAX_FILES = 5000


def _raw_table_files(path: Path) -> List[Path]:
    """Raw CSV / CSV.GZ tables at the root or up to two folders below it.

    Hidden entries are skipped; the listing is bounded so a scan of a large
    unrelated tree stays cheap. Only names and sizes are read, never rows.
    """

    found: List[Path] = []
    for root, dirs, files in os.walk(path):
        depth = len(Path(root).relative_to(path).parts)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")) if depth < _RAW_SCAN_DEPTH else []
        for name in sorted(files):
            if name.startswith(".") or not (name.endswith(".csv") or name.endswith(".csv.gz")):
                continue
            found.append(Path(root) / name)
            if len(found) >= _RAW_SCAN_MAX_FILES:
                return found
    return found


def _export_source_data_path(path: Path) -> str:
    """Return the source folder an EasyICU export manifest names, if it exists.

    Only the manifest's own ``data_path`` is read; an absent, unreadable or
    self-referencing entry yields ``""`` rather than a guessed folder.
    """

    for name in _MODULE_MANIFESTS:
        manifest = path / name
        if not manifest.is_file():
            continue
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        raw = payload.get("data_path") if isinstance(payload, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            return ""
        try:
            candidate = Path(raw).expanduser().resolve()
            if candidate.is_dir() and candidate != path.resolve():
                return str(candidate)
        except OSError:
            return ""
        return ""
    return ""


def _check_data_status(path: Path, db_key: str) -> Dict[str, Any]:
    """Count prepared parquet (flat + shard dirs) vs raw csv, and judge ready.

    Pure pathlib implementation kept here so the backend does not transitively
    import a UI runtime.
    """
    parquet_files = [f for f in path.glob("*.parquet") if not f.name.startswith(".")]
    parquet_names = [f.stem for f in parquet_files]
    parquet_count = len(parquet_files)

    # Shard directories (e.g. chartevents/1.parquet) count as one table each.
    try:
        for sub in path.iterdir():
            if sub.is_dir() and next(sub.glob("[0-9]*.parquet"), None) is not None:
                parquet_count += 1
                parquet_names.append(sub.name)
    except OSError:
        pass

    csv_files = _raw_table_files(path)

    required = _CORE_TABLES.get(db_key, [])
    found = {n.lower() for n in parquet_names}
    ready = False
    missing: List[str] = []
    if parquet_count > 0:
        missing = [t for t in required if t not in found]
        ready = len(missing) <= 1  # tolerate one missing core table
    return {
        "parquet_count": parquet_count,
        "csv_count": len(csv_files),
        "ready": ready,
        "missing_tables": [] if ready else missing,
    }


def _mappable_modules() -> int:
    """Number of feature-module groups EasyICU can map (the 19 catalog groups)."""
    try:
        from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL

        return len(CONCEPT_GROUPS_INTERNAL)
    except Exception:
        return 19


def _estimate_size(path: Path) -> Optional[str]:
    """Rough total size of raw csv(.gz) files, formatted for display."""
    total = 0
    try:
        for f in _raw_table_files(path):
            try:
                total += f.stat().st_size
            except OSError:
                continue
    except OSError:
        return None
    if total <= 0:
        return None
    gb = total / (1024**3)
    if gb >= 1:
        return f"~{gb:.1f} GB"
    mb = total / (1024**2)
    return f"~{mb:.0f} MB"
